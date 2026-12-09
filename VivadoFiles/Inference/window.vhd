----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: imu_window - rtl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Fixed size sliding windows of IMU samples: samples go in one per transfer and every complete window of
--              G_WINDOW_SIZE samples comes out as a stream, then the window slides on by G_STRIDE samples. With G_PASSES > 1
--              the same window is streamed out G_PASSES times before it slides.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - G_PASSES: stream every window several times before sliding (one pass per network in network_runner)
-- Additional Comments:
-- One transfer is one complete IMU sample (G_NUM_CHANNELS x G_DATA_WIDTH bits).
-- Both interfaces use synchronous ready/valid. Reset is active high.
-- No RAM contents are reset. Output data is meaningful only when valid_out = 1.
-- The buffer is a block RAM ring. The RAM output register is also a one word elastic output stage.
-- One invalid cycle between successive windows is intentional.
-- network_runner instantiates this block three times (Raw, FIR, IIR) next to the acquisition BRAM and streams the windows
-- to the loaded network. The PC tools read G_WINDOW_SIZE from this file (PCFiles/dataset/imu_hardware_settings.py): keep
-- the generics in the form 'name : positive := value'.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity imu_window is
    generic (
        G_NUM_CHANNELS : positive := 6;
        G_DATA_WIDTH   : positive := 16;
        G_WINDOW_SIZE  : positive := 147; -- About 3 s at 783.58 Hz / 16.
        G_STRIDE       : positive := 1;                           -- samples the window slides on
        G_PASSES       : positive := 1;                           -- times a window is streamed out before it slides
        G_BUFFER_SIZE  : positive := 512                          -- samples the RAM holds
    );
    port (
        -- clock and reset
        clk       : in  std_logic;
        rst       : in  std_logic;                                -- synchronous, active high

        -- samples in
        data_in   : in  std_logic_vector(G_NUM_CHANNELS*G_DATA_WIDTH-1 downto 0);
        valid_in  : in  std_logic;
        ready_in  : out std_logic;                                -- there is room for a sample

        -- window out: one sample per transfer
        data_out  : out std_logic_vector(G_NUM_CHANNELS*G_DATA_WIDTH-1 downto 0);
        valid_out : out std_logic;
        ready_out : in  std_logic
    );
end entity imu_window;

architecture rtl of imu_window is
    constant C_WIDTH : positive := G_NUM_CHANNELS*G_DATA_WIDTH;    -- bits per sample
    subtype addr_t is natural range 0 to G_BUFFER_SIZE-1;
    type ram_t is array (0 to G_BUFFER_SIZE-1) of
        std_logic_vector(C_WIDTH-1 downto 0);
    signal ram : ram_t;
    attribute ram_style : string;
    attribute ram_style of ram : signal is "block";

    signal wr_ptr, rd_ptr, window_start_ptr : addr_t := 0;         -- write position / read position / first sample of the window
    -- Number of retained samples, including all pending/active windows.
    signal used_samples : natural range 0 to G_BUFFER_SIZE := 0;
    -- Number of synchronous RAM reads issued for the current window.
    signal issued : natural range 0 to G_WINDOW_SIZE := 0;
    -- Passes of the current window that are complete (never more than G_PASSES-1; the range has room for the +1 that
    -- synthesis checks statically even when G_PASSES is 1).
    signal passes_done : natural range 0 to G_PASSES := 0;
    signal ram_q : std_logic_vector(C_WIDTH-1 downto 0);            -- RAM output register
    signal out_valid : std_logic := '0';                            -- ram_q holds a sample that is not taken yet
    signal input_ready, write_en, read_en, take_out, end_of_pass, slide : std_logic; -- enables: write / read / output taken / pass done / window done

    -- Add a constant or small offset, wrapping without a modulo divider.
    -- Requires 1 <= step <= G_BUFFER_SIZE.
    function advance(p : addr_t; step : positive) return addr_t is
    begin
        if p >= G_BUFFER_SIZE-step then
            return p-(G_BUFFER_SIZE-step);
        else
            return p+step;
        end if;
    end function;
begin
    -- Generic checks at elaboration.
    assert G_STRIDE <= G_WINDOW_SIZE
        report "G_STRIDE must be <= G_WINDOW_SIZE" severity failure;
    assert G_BUFFER_SIZE >= G_WINDOW_SIZE
        report "G_BUFFER_SIZE must be >= G_WINDOW_SIZE" severity failure;

    -- Backpressure is based on free RAM space, NOT on readout activity.
    -- When full, wait until the current window retires (conservative by 1 clk).
    input_ready <= '1' when rst = '0' and used_samples < G_BUFFER_SIZE else '0';
    ready_in <= input_ready;
    write_en <= valid_in and input_ready;

    data_out <= ram_q;
    valid_out <= out_valid when rst = '0' else '0';
    take_out <= out_valid and ready_out and not rst;

    -- The RAM output register is also a one-word elastic output stage.
    -- Load it when empty, or replace it on the same edge as a transfer.
    -- A complete window must be present before its first read is issued.
    read_en <= '1' when rst = '0' and used_samples >= G_WINDOW_SIZE
        and issued < G_WINDOW_SIZE
        and (out_valid = '0' or ready_out = '1') else '0';

    -- All N reads have been issued and the last registered word is accepted: the pass is done. After the last pass
    -- the window slides on.
    end_of_pass <= '1' when take_out = '1' and issued = G_WINDOW_SIZE else '0';
    slide <= '1' when end_of_pass = '1' and passes_done = G_PASSES-1 else '0';

    -- Simple dual-port synchronous RAM: independent write and read enables.
    -- No read/write address collision: a full buffer prohibits writing,
    -- and all read addresses belong to an already retained complete window.
    -- RAM process: only the memory, so it maps to block RAM.
    memory : process(clk)
    begin
        if rising_edge(clk) then
            if write_en = '1' then
                ram(wr_ptr) <= data_in;
            end if;
            if read_en = '1' then
                ram_q <= ram(rd_ptr);
            end if;
        end if;
    end process;

    -- Pointers, sample count and output valid.
    control : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                wr_ptr <= 0;
                rd_ptr <= 0;
                window_start_ptr <= 0;
                used_samples <= 0;
                issued <= 0;
                passes_done <= 0;
                out_valid <= '0';
            else
                -- Independent input path.
                if write_en = '1' then
                    wr_ptr <= advance(wr_ptr, 1);
                end if;

                -- Retire only G_STRIDE samples, after the last output handshake.
                -- The remaining samples are needed by overlapping windows.
                if slide = '1' then
                    if write_en = '1' then
                        used_samples <= used_samples-G_STRIDE+1;
                    else
                        used_samples <= used_samples-G_STRIDE;
                    end if;
                elsif write_en = '1' then
                    used_samples <= used_samples+1;
                end if;

                -- Read path: one word per clock within a ready window.
                -- One invalid cycle between successive passes and windows is intentional.
                if slide = '1' then
                    window_start_ptr <= advance(window_start_ptr, G_STRIDE);
                    rd_ptr <= advance(window_start_ptr, G_STRIDE);
                    issued <= 0;
                    passes_done <= 0;
                elsif end_of_pass = '1' then  -- the same window again
                    rd_ptr <= window_start_ptr;
                    issued <= 0;
                    passes_done <= passes_done+1;
                elsif read_en = '1' then
                    rd_ptr <= advance(rd_ptr, 1);
                    issued <= issued+1;
                end if;

                if read_en = '1' then
                    out_valid <= '1';
                elsif take_out = '1' then
                    out_valid <= '0';
                end if;
            end if;
        end if;
    end process;
end architecture rtl;
