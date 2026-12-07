library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity CTRL_rate_test is
    generic (
        CLOCK_HZ    : positive := 125_000_000;
        SPI_HZ      : positive := 4_000_000;
        DEBOUNCE_MS : positive := 20;
        BOOT_MS     : positive := 15;
        SETTLE_MS   : positive := 150
    );
    port (
        clk       : in std_logic;
        rst       : in std_logic;
        en        : in std_logic;
        MISO      : in std_logic;
        MOSI      : out std_logic;
        SCLK      : out std_logic;
        CS        : out std_logic;
        dataOUT   : out std_logic_vector(95 downto 0);
        dataReady : out std_logic;
        sample_index  : out std_logic_vector(31 downto 0);
        active_odr_hz : out std_logic_vector(15 downto 0);
        active_mode   : out std_logic_vector(1 downto 0);
        active_preset : out std_logic_vector(2 downto 0);
        config_busy   : out std_logic;
        led           : out std_logic_vector(7 downto 0)
    );
end entity;

architecture rtl of CTRL_rate_test is
    constant MODE_LOW_POWER : std_logic_vector(1 downto 0) := "00";
    constant MODE_NORMAL    : std_logic_vector(1 downto 0) := "01";
    constant MODE_HP        : std_logic_vector(1 downto 0) := "10";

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

    constant HALF_CYCLES     : positive := (CLOCK_HZ + 2 * SPI_HZ - 1) / (2 * SPI_HZ);
    constant CYCLES_PER_MS   : positive := CLOCK_HZ / 1_000;
    constant DEBOUNCE_CYCLES : positive := CYCLES_PER_MS * DEBOUNCE_MS;
    constant BOOT_CYCLES     : positive := CYCLES_PER_MS * BOOT_MS;
    constant SETTLE_CYCLES   : positive := CYCLES_PER_MS * SETTLE_MS;
    constant BURST_BITS      : positive := 104;

    subtype preset_index_type is natural range PRESETS'low to PRESETS'high;
    type state_type is (BOOT_WAIT, CONFIG_WRITE, CONFIG_WAIT, VERIFY_READ, VERIFY_WAIT,
                        CONFIG_ERROR, SETTLE_WAIT,
                        STATUS_READ, STATUS_WAIT, SAMPLE_READ, SAMPLE_WAIT);

    signal state : state_type;
    signal requested_preset, target_preset, applied_preset : preset_index_type;
    signal target_registers : register_table;
    signal config_index : natural range register_table'low to register_table'high;
    signal boot_count : natural range 0 to BOOT_CYCLES - 1;
    signal settle_count : natural range 0 to SETTLE_CYCLES - 1;
    signal busy, discard_sample : std_logic;
    signal next_sample_index : unsigned(31 downto 0);

    signal reset_pipe : std_logic_vector(1 downto 0) := "11";
    signal button_pipe : std_logic_vector(1 downto 0);
    signal debounced_button : std_logic;
    signal debounce_count : natural range 0 to DEBOUNCE_CYCLES - 1;
    attribute ASYNC_REG : string;
    attribute ASYNC_REG of reset_pipe, button_pipe : signal is "TRUE";

    signal spi_start, spi_done, spi_active, spi_clock : std_logic;
    signal spi_command, shift_out : std_logic_vector(15 downto 0);
    signal spi_receive : std_logic_vector(BURST_BITS - 1 downto 0);
    signal spi_length, bits_remaining : natural range 0 to BURST_BITS;
    signal half_count : natural range 0 to HALF_CYCLES - 1;
begin
    assert SPI_HZ <= 10_000_000 report "LSM6DSO32 SPI exceeds 10 MHz" severity failure;

    active_odr_hz <= std_logic_vector(to_unsigned(PRESETS(applied_preset).odr_hz, 16));
    active_mode <= PRESETS(applied_preset).mode;
    active_preset <= std_logic_vector(to_unsigned(applied_preset, 3));
    config_busy <= busy;
    led <= x"0F" when state = CONFIG_ERROR else
        "0000" & busy & std_logic_vector(to_unsigned(applied_preset, 3));
    target_registers <= registers_for(PRESETS(target_preset));
    CS <= not spi_active;
    SCLK <= spi_clock;

    reset_sync : process (clk, rst)
    begin
        if rst = '1' then
            reset_pipe <= "11";
        elsif rising_edge(clk) then
            reset_pipe <= reset_pipe(0) & '0';
        end if;
    end process;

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
                    when BOOT_WAIT =>
                        if boot_count = BOOT_CYCLES - 1 then
                            target_preset <= requested_preset;
                            state <= CONFIG_WRITE;
                        else
                            boot_count <= boot_count + 1;
                        end if;

                    when CONFIG_WRITE =>
                        spi_command <= target_registers(config_index);
                        spi_length <= 16;
                        spi_start <= '1';
                        state <= CONFIG_WAIT;

                    when CONFIG_WAIT =>
                        if spi_done = '1' then
                            if config_index = target_registers'high then
                                config_index <= 0;
                                state <= VERIFY_READ;
                            else
                                config_index <= config_index + 1;
                                state <= CONFIG_WRITE;
                            end if;
                        end if;

                    when VERIFY_READ =>
                        spi_command <= '1' & target_registers(config_index)(14 downto 8) & x"00";
                        spi_length <= 16;
                        spi_start <= '1';
                        state <= VERIFY_WAIT;

                    when VERIFY_WAIT =>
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

                    when CONFIG_ERROR =>
                        null; -- BTN0 reset retries configuration.

                    when SETTLE_WAIT =>
                        if settle_count = SETTLE_CYCLES - 1 then
                            discard_sample <= '1';
                            state <= SAMPLE_READ;
                        else
                            settle_count <= settle_count + 1;
                        end if;

                    when STATUS_READ =>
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

                    when STATUS_WAIT =>
                        if spi_done = '1' then
                            if spi_receive(1 downto 0) = "11" then
                                state <= SAMPLE_READ;
                            else
                                state <= STATUS_READ;
                            end if;
                        end if;

                    when SAMPLE_READ =>
                        spi_command <= x"A200"; -- Start at OUTX_L_G, then read all twelve bytes.
                        spi_length <= BURST_BITS;
                        spi_start <= '1';
                        state <= SAMPLE_WAIT;

                    when SAMPLE_WAIT =>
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
