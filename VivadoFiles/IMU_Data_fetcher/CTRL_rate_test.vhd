----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: CTRL_rate_test - rtl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: SPI master and acquisition control for the IMU (LSM6DSO32) with a selectable output data rate. Every press of the
--              button (en) steps to the next of 8 presets (52..833 Hz) and configures the sensor again between two samples.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Not instantiated by any block design or script at the moment. It replaces CTRL and addrSM: SPI and sample sequencing in one block.
-- After reset: wait BOOT_MS, write the registers of the preset, read them back (error: led = 0x0F until reset),
-- wait SETTLE_MS, discard the first sample, then poll STATUS_REG and read all 12 bytes of a sample in one burst.
-- dataOUT is the same layout as addrSM: accelerometer in bits 95..48, gyroscope in 47..0, low byte first.
-- Presets: ODR in the upper nibble of the control registers, the mode sets the accelerometer and gyroscope
-- high performance bits. active_mode: 00 low power, 01 normal, 10 high performance.
-- SPI mode 3: MOSI changes on the falling SCLK edge, MISO is sampled on the rising edge, at most 10 MHz.
-- led: 0x0F on a configuration error, else config_busy in bit 3 and the applied preset in bits 2..0.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity CTRL_rate_test is
    generic (
        -- Clock and timing: all times are in milliseconds and become clock counts below
        CLOCK_HZ    : positive := 125_000_000;               -- frequency of clk in Hz
        SPI_HZ      : positive := 4_000_000;                 -- SPI clock, at most 10 MHz
        DEBOUNCE_MS : positive := 20;                        -- button must be stable this long
        BOOT_MS     : positive := 15;                        -- wait for the sensor to start after reset
        SETTLE_MS   : positive := 150                        -- wait after a configuration, for the filters to settle
    );
    port (
        -- clock and reset
        clk       : in std_logic;
        rst       : in std_logic;                            -- asynchronous, active high
        -- button and SPI bus
        en        : in std_logic;                            -- next preset (asynchronous, debounced here)
        MISO      : in std_logic;
        MOSI      : out std_logic;
        SCLK      : out std_logic;
        CS        : out std_logic;                           -- chip select, active low
        -- sample
        dataOUT   : out std_logic_vector(95 downto 0);       -- accelerometer & gyroscope
        dataReady : out std_logic;                           -- one clock pulse: dataOUT is a new sample
        sample_index  : out std_logic_vector(31 downto 0);   -- number of the sample since reset
        -- settings in use
        active_odr_hz : out std_logic_vector(15 downto 0);   -- output data rate of the applied preset
        active_mode   : out std_logic_vector(1 downto 0);    -- 00 low power, 01 normal, 10 high performance
        active_preset : out std_logic_vector(2 downto 0);    -- index of the applied preset
        config_busy   : out std_logic;                       -- from reset or a preset change until the first sample with the new settings
        led           : out std_logic_vector(7 downto 0)     -- see Additional Comments
    );
end entity;

architecture rtl of CTRL_rate_test is
    -- Power modes of the sensor
    constant MODE_LOW_POWER : std_logic_vector(1 downto 0) := "00";
    constant MODE_NORMAL    : std_logic_vector(1 downto 0) := "01";
    constant MODE_HP        : std_logic_vector(1 downto 0) := "10";

    -- A preset: output data rate in Hz, the byte for the ODR bits of the control registers, the power mode
    type preset_type is record
        odr_hz   : positive;
        odr_byte : std_logic_vector(7 downto 0);
        mode     : std_logic_vector(1 downto 0);
    end record;
    type preset_table is array (natural range <>) of preset_type;
    -- ODR occupies the upper nibble. A zero lower nibble keeps ±4 g and ±250 dps.
    constant PRESETS : preset_table := (
        (52,  x"30", MODE_LOW_POWER),
        (52,  x"30", MODE_HP),
        (104, x"40", MODE_NORMAL),
        (104, x"40", MODE_HP),
        (208, x"50", MODE_NORMAL),
        (208, x"50", MODE_HP),
        (416, x"60", MODE_HP),
        (833, x"70", MODE_HP)
    );

    -- Registers to write for a preset: address and value. 0 is the WHO_AM_I that is only read back.
    type register_table is array (0 to 5) of std_logic_vector(15 downto 0);
    function registers_for(preset : preset_type) return register_table is
        variable registers : register_table := (
            x"0F6C", -- WHO_AM_I, read only.
            x"1244", -- BDU and address auto-increment.
            x"1500", -- Accelerometer high-performance setting.
            x"1600", -- Gyroscope high-performance setting.
            x"10" & preset.odr_byte,
            x"11" & preset.odr_byte
        );
    begin
        if preset.mode /= MODE_HP then
            registers(2) := x"1510";
            registers(3) := x"1680";
        end if;
        return registers;
    end function;

    -- Times in clocks
    constant HALF_CYCLES     : positive := (CLOCK_HZ + 2 * SPI_HZ - 1) / (2 * SPI_HZ); -- clocks per half SPI clock, rounded up
    constant CYCLES_PER_MS   : positive := CLOCK_HZ / 1_000;
    constant DEBOUNCE_CYCLES : positive := CYCLES_PER_MS * DEBOUNCE_MS;
    constant BOOT_CYCLES     : positive := CYCLES_PER_MS * BOOT_MS;
    constant SETTLE_CYCLES   : positive := CYCLES_PER_MS * SETTLE_MS;
    constant BURST_BITS      : positive := 104;              -- command byte and 12 data bytes of a sample burst

    -- Acquisition state machine
    subtype preset_index_type is natural range PRESETS'low to PRESETS'high;
    type state_type is (BOOT_WAIT, CONFIG_WRITE, CONFIG_WAIT, VERIFY_READ, VERIFY_WAIT,
                        CONFIG_ERROR, SETTLE_WAIT,
                        STATUS_READ, STATUS_WAIT, SAMPLE_READ, SAMPLE_WAIT);

    signal state : state_type;                               -- acquisition state
    signal requested_preset, target_preset, applied_preset : preset_index_type; -- chosen by the button / being configured / in use
    signal target_registers : register_table;                -- registers of the target preset
    signal config_index : natural range register_table'low to register_table'high; -- register being written or read back
    signal boot_count : natural range 0 to BOOT_CYCLES - 1;
    signal settle_count : natural range 0 to SETTLE_CYCLES - 1;
    signal busy, discard_sample : std_logic;                 -- configuring / the next sample is thrown away
    signal next_sample_index : unsigned(31 downto 0);        -- index of the next published sample

    -- Reset and button synchronizers, button debouncer
    signal reset_pipe : std_logic_vector(1 downto 0) := "11";
    signal button_pipe : std_logic_vector(1 downto 0);
    signal debounced_button : std_logic;
    signal debounce_count : natural range 0 to DEBOUNCE_CYCLES - 1;
    attribute ASYNC_REG : string;
    attribute ASYNC_REG of reset_pipe, button_pipe : signal is "TRUE";

    -- SPI engine: start/done handshake with the acquisition process
    signal spi_start, spi_done, spi_active, spi_clock : std_logic;
    signal spi_command, shift_out : std_logic_vector(15 downto 0); -- bits to send / being shifted out
    signal spi_receive : std_logic_vector(BURST_BITS - 1 downto 0); -- bits received, last one in bit 0
    signal spi_length, bits_remaining : natural range 0 to BURST_BITS; -- bits to transfer / still to go
    signal half_count : natural range 0 to HALF_CYCLES - 1;  -- clocks left in this half SPI clock
begin
    assert SPI_HZ <= 10_000_000 report "LSM6DSO32 SPI exceeds 10 MHz" severity failure;

    -- Status outputs and SPI pins
    active_odr_hz <= std_logic_vector(to_unsigned(PRESETS(applied_preset).odr_hz, 16));
    active_mode <= PRESETS(applied_preset).mode;
    active_preset <= std_logic_vector(to_unsigned(applied_preset, 3));
    config_busy <= busy;
    led <= x"0F" when state = CONFIG_ERROR else
        "0000" & busy & std_logic_vector(to_unsigned(applied_preset, 3));
    target_registers <= registers_for(PRESETS(target_preset));
    CS <= not spi_active;
    SCLK <= spi_clock;

    -- Reset: asserted at once, released in step with clk.
    reset_sync : process (clk, rst)
    begin
        if rst = '1' then
            reset_pipe <= "11";
        elsif rising_edge(clk) then
            reset_pipe <= reset_pipe(0) & '0';
        end if;
    end process;

    -- Button: synchronize, debounce, and step to the next preset on every press.
    button : process (clk)
    begin
        if rising_edge(clk) then
            if reset_pipe(1) = '1' then
                button_pipe <= "00";
                debounced_button <= '0';
                debounce_count <= 0;
                requested_preset <= PRESETS'low;
            else
                button_pipe <= button_pipe(0) & en;
                if button_pipe(1) = debounced_button then
                    debounce_count <= 0;
                elsif debounce_count = DEBOUNCE_CYCLES - 1 then
                    debounce_count <= 0;
                    debounced_button <= button_pipe(1);
                    if button_pipe(1) = '1' then
                        if requested_preset = PRESETS'high then
                            requested_preset <= PRESETS'low;
                        else
                            requested_preset <= requested_preset + 1;
                        end if;
                    end if;
                else
                    debounce_count <= debounce_count + 1;
                end if;
            end if;
        end if;
    end process;

    -- Acquisition: configure, verify, then poll the status and read the samples. The SPI engine does the transfers.
    acquisition : process (clk)
    begin
        if rising_edge(clk) then
            spi_start <= '0';
            dataReady <= '0';
            if reset_pipe(1) = '1' then
                state <= BOOT_WAIT;
                boot_count <= 0;
                settle_count <= 0;
                config_index <= 1;
                target_preset <= PRESETS'low;
                applied_preset <= PRESETS'low;
                busy <= '1';
                discard_sample <= '0';
                next_sample_index <= (others => '0');
                sample_index <= (others => '0');
                dataOUT <= (others => '0');
                spi_command <= (others => '0');
                spi_length <= 0;
            else
                case state is
                    when BOOT_WAIT =>                        -- wait for the sensor to start
                        if boot_count = BOOT_CYCLES - 1 then
                            target_preset <= requested_preset;
                            state <= CONFIG_WRITE;
                        else
                            boot_count <= boot_count + 1;
                        end if;

                    when CONFIG_WRITE =>                     -- write one register of the preset
                        spi_command <= target_registers(config_index);
                        spi_length <= 16;
                        spi_start <= '1';
                        state <= CONFIG_WAIT;

                    when CONFIG_WAIT =>                      -- next register, or read them back
                        if spi_done = '1' then
                            if config_index = target_registers'high then
                                config_index <= 0;
                                state <= VERIFY_READ;
                            else
                                config_index <= config_index + 1;
                                state <= CONFIG_WRITE;
                            end if;
                        end if;

                    when VERIFY_READ =>                      -- read one register back
                        spi_command <= '1' & target_registers(config_index)(14 downto 8) & x"00";
                        spi_length <= 16;
                        spi_start <= '1';
                        state <= VERIFY_WAIT;

                    when VERIFY_WAIT =>                      -- compare with the value that was written
                        if spi_done = '1' then
                            if spi_receive(7 downto 0) /= target_registers(config_index)(7 downto 0) then
                                state <= CONFIG_ERROR;
                            elsif config_index = target_registers'high then
                                config_index <= 1;
                                settle_count <= 0;
                                state <= SETTLE_WAIT;
                            else
                                config_index <= config_index + 1;
                                state <= VERIFY_READ;
                            end if;
                        end if;

                    when CONFIG_ERROR =>                     -- stay until reset
                        null; -- BTN0 reset retries configuration.

                    when SETTLE_WAIT =>                      -- let the filters settle, then read a sample that is thrown away
                        if settle_count = SETTLE_CYCLES - 1 then
                            discard_sample <= '1';
                            state <= SAMPLE_READ;
                        else
                            settle_count <= settle_count + 1;
                        end if;

                    when STATUS_READ =>                      -- a new preset starts a configuration, else read STATUS_REG
                        if requested_preset /= applied_preset then
                            busy <= '1';
                            target_preset <= requested_preset;
                            state <= CONFIG_WRITE;
                        else
                            spi_command <= x"9E00"; -- Read STATUS_REG.
                            spi_length <= 16;
                            spi_start <= '1';
                            state <= STATUS_WAIT;
                        end if;

                    when STATUS_WAIT =>                      -- both data available bits set: read the sample
                        if spi_done = '1' then
                            if spi_receive(1 downto 0) = "11" then
                                state <= SAMPLE_READ;
                            else
                                state <= STATUS_READ;
                            end if;
                        end if;

                    when SAMPLE_READ =>                      -- read all 12 bytes in one burst
                        spi_command <= x"A200"; -- Start at OUTX_L_G, then read all twelve bytes.
                        spi_length <= BURST_BITS;
                        spi_start <= '1';
                        state <= SAMPLE_WAIT;

                    when SAMPLE_WAIT =>                      -- publish the sample (the first one after a configuration is dropped)
                        if spi_done = '1' then
                            if discard_sample = '1' then
                                discard_sample <= '0';
                                applied_preset <= target_preset;
                                busy <= '0';
                            else
                                for byte_index in 0 to 11 loop
                                    dataOUT(8 * byte_index + 7 downto 8 * byte_index) <=
                                        spi_receive(95 - 8 * byte_index downto 88 - 8 * byte_index);
                                end loop;
                                sample_index <= std_logic_vector(next_sample_index);
                                next_sample_index <= next_sample_index + 1;
                                dataReady <= '1';
                            end if;
                            state <= STATUS_READ;
                        end if;
                end case;
            end if;
        end if;
    end process;

    -- SPI engine, one transfer per spi_start. CS is low while spi_active is high.
    -- Mode 3. Drive MOSI on falling SCLK edges and sample MISO on rising edges.
    spi : process (clk)
    begin
        if rising_edge(clk) then
            spi_done <= '0';
            if reset_pipe(1) = '1' then
                spi_active <= '0';
                spi_clock <= '1';
                MOSI <= '0';
                shift_out <= (others => '0');
                spi_receive <= (others => '0');
                bits_remaining <= 0;
                half_count <= 0;
            elsif spi_active = '0' then
                if spi_start = '1' then
                    spi_active <= '1';
                    shift_out <= spi_command;
                    spi_receive <= (others => '0');
                    bits_remaining <= spi_length;
                    half_count <= HALF_CYCLES - 1;
                end if;
            elsif half_count > 0 then
                half_count <= half_count - 1;
            elsif bits_remaining = 0 then
                spi_active <= '0';
                spi_done <= '1';
            else
                half_count <= HALF_CYCLES - 1;
                spi_clock <= not spi_clock;
                if spi_clock = '1' then
                    MOSI <= shift_out(15);
                    shift_out <= shift_out(14 downto 0) & '0';
                else
                    spi_receive <= spi_receive(BURST_BITS - 2 downto 0) & MISO;
                    bits_remaining <= bits_remaining - 1;
                end if;
            end if;
        end if;
    end process;
end architecture;
