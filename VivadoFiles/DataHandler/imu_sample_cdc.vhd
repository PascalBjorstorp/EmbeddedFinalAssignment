----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: sample_cdc - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Moves one 96 bit IMU sample from the fetch clock to the system clock through a 16 deep
--              asynchronous FIFO (distributed RAM, first word fall through).
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Reset: rst is asynchronous. reset_hold stretches it for 8 fetch clocks to reset the FIFO, xpm_cdc_async_rst
-- gives the system clock side its own reset. rst_out is high until both sides of the FIFO are ready.
-- A write to a full FIFO would lose a sample, so it sets a sticky overflow flag instead. Writes and reads then
-- stop until the next reset and the consumer sees overflow (fetch domain flag, synchronized to clk).
-- consume lets the consumer hold a sample in the FIFO; data_ready is high in the clock the word is taken.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
library xpm;
use xpm.vcomponents.all;

entity sample_cdc is
    port (
        -- The order is the order of the positional port maps in the testbenches.
        fetch_clk  : in  std_logic;                               -- write clock, from the IMU fetcher
        clk        : in  std_logic;                               -- read clock, system clock
        rst        : in  std_logic;                               -- asynchronous reset, active high
        data_in    : in  std_logic_vector(95 downto 0);           -- one six-axis sample (fetch_clk domain)
        activate   : in  std_logic;                               -- data_in is valid: write it to the FIFO (fetch_clk domain)
        data_out   : out std_logic_vector(95 downto 0);           -- oldest sample in the FIFO (clk domain)
        data_ready : out std_logic;                               -- data_out is taken this clock (clk domain)
        rst_out    : out std_logic;                               -- reset for the logic behind the FIFO (clk domain)
        consume    : in std_logic := '1';                         -- the consumer can take a sample now (clk domain)
        overflow   : out std_logic                                -- a sample was lost: sticky until reset (clk domain)
    );
end sample_cdc;

architecture Behavioral of sample_cdc is
    signal reset_hold : std_logic_vector(7 downto 0) := (others => '1'); -- reset stretched over 8 fetch clocks
    signal fifo_reset : std_logic := '1';                           -- reset input of the FIFO
    signal src_ready, dst_reset : std_logic;                        -- fetch side usable / reset of the clk domain
    signal ready_sync : std_logic_vector(2 downto 0) := (others => '0'); -- src_ready brought into the clk domain
    signal full, empty, wr_busy, rd_busy, wr_en, rd_en, ready : std_logic; -- FIFO status and enables
    signal overflow_src : std_logic := '0';                         -- overflow flag in the fetch domain
    signal overflow_sync : std_logic_vector(2 downto 0) := (others => '0'); -- overflow flag brought into the clk domain
    -- Synchronizer flip-flops: keep them together and exempt from timing
    attribute ASYNC_REG : string;
    attribute ASYNC_REG of reset_hold, ready_sync, overflow_sync : signal is "TRUE";
begin
    -- Reset stretcher. The fetch clock is stopped while the board is in reset, so rst sets the register asynchronously
    -- and the zero shifts in after rst is released.
    process(fetch_clk,rst)
    begin
        if rst = '1' then
            reset_hold <= (others => '1');
        elsif rising_edge(fetch_clk) then
            reset_hold <= reset_hold(6 downto 0) & '0'; -- Fetch clock stops during board reset.
        end if;
    end process;

    -- The FIFO reset comes from a flip-flop, not straight from the shift register.
    process(fetch_clk)
    begin
        if rising_edge(fetch_clk) then
            fifo_reset <= reset_hold(7);
        end if;
    end process;

    -- Reset for the clk domain: asserted at once, released on a clk edge.
    reset_sync : xpm_cdc_async_rst
        generic map(DEST_SYNC_FF => 4, INIT_SYNC_FF => 1, RST_ACTIVE_HIGH => 1)
        port map(src_arst => rst, dest_clk => clk, dest_arst => dst_reset);

    -- The write side is usable when its reset is over and the FIFO is out of reset.
    src_ready <= not reset_hold(7) and not fifo_reset and not wr_busy;
    -- Three flip-flops carry src_ready into the clk domain.
    process(clk,dst_reset)
    begin
        if dst_reset = '1' then
            ready_sync <= (others => '0');
        elsif rising_edge(clk) then
            ready_sync <= ready_sync(1 downto 0) & src_ready;
        end if;
    end process;

    -- The read side is usable when src_ready has arrived and the FIFO read side is out of reset.
    ready <= not dst_reset and ready_sync(2) and not rd_busy;
    rst_out <= not ready;
    -- A full FIFO is a real acquisition failure, not a silently discarded sample.
    -- Sticky overflow flag in the fetch domain.
    process(fetch_clk,rst)
    begin
        if rst = '1' then
            overflow_src <= '0';
        elsif rising_edge(fetch_clk) then
            if activate = '1' and src_ready = '1' and full = '1' then
                overflow_src <= '1';
            end if;
        end if;
    end process;
    -- Three flip-flops carry the flag into the clk domain.
    process(clk,dst_reset)
    begin
        if dst_reset = '1' then
            overflow_sync <= (others => '0');
        elsif rising_edge(clk) then
            overflow_sync <= overflow_sync(1 downto 0) & overflow_src;
        end if;
    end process;

    overflow <= overflow_sync(2);
    -- Write when the sample is valid and there is room. Read when the consumer wants one and the FIFO has one.
    -- After an overflow both stop.
    wr_en <= activate and src_ready and not full and not rst and not overflow_src;
    rd_en <= ready and not empty and consume and not overflow_sync(2);
    data_ready <= rd_en;

    -- 96 bit x 16 FIFO with separate write (fetch_clk) and read (clk) clocks. Unused status outputs are left open.
    sample_fifo : xpm_fifo_async
        generic map(
            FIFO_MEMORY_TYPE => "distributed",
            FIFO_WRITE_DEPTH => 16,
            WRITE_DATA_WIDTH => 96,
            READ_DATA_WIDTH => 96,
            READ_MODE => "fwft",
            FIFO_READ_LATENCY => 0,
            CDC_SYNC_STAGES => 3,
            USE_ADV_FEATURES => "0000"
        )
        port map(
            sleep => '0', rst => fifo_reset,
            wr_clk => fetch_clk, wr_en => wr_en, din => data_in, full => full,
            wr_rst_busy => wr_busy, prog_full => open, wr_data_count => open,
            overflow => open, almost_full => open, wr_ack => open,
            rd_clk => clk, rd_en => rd_en, dout => data_out, empty => empty,
            rd_rst_busy => rd_busy, prog_empty => open, rd_data_count => open,
            underflow => open, almost_empty => open, data_valid => open,
            injectsbiterr => '0', injectdbiterr => '0', sbiterr => open, dbiterr => open
        );
end Behavioral;
