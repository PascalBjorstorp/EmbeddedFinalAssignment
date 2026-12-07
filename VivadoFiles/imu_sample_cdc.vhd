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
-- Description: 96-bit sample transfer between clock domains.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
library xpm;
use xpm.vcomponents.all;

entity sample_cdc is
    port (
        fetch_clk  : in  std_logic;
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in  std_logic_vector(95 downto 0);
        activate   : in  std_logic;
        data_out   : out std_logic_vector(95 downto 0);
        data_ready : out std_logic;
        rst_out    : out std_logic
    );
end sample_cdc;

architecture Behavioral of sample_cdc is
    signal reset_hold : std_logic_vector(7 downto 0) := (others => '1');
    signal fifo_reset : std_logic := '1';
    signal src_ready, dst_reset : std_logic;
    signal ready_sync : std_logic_vector(2 downto 0) := (others => '0');
    signal full, empty, wr_busy, rd_busy, wr_en, rd_en, ready : std_logic;
    attribute ASYNC_REG : string;
    attribute ASYNC_REG of reset_hold, ready_sync : signal is "TRUE";
begin
    process(fetch_clk,rst)
    begin
        if rst = '1' then
            reset_hold <= (others => '1');
        elsif rising_edge(fetch_clk) then
            reset_hold <= reset_hold(6 downto 0) & '0'; -- Fetch clock stops during board reset.
        end if;
    end process;

    process(fetch_clk)
    begin
        if rising_edge(fetch_clk) then
            fifo_reset <= reset_hold(7);
        end if;
    end process;

    reset_sync : xpm_cdc_async_rst
        generic map(DEST_SYNC_FF => 4, INIT_SYNC_FF => 1, RST_ACTIVE_HIGH => 1)
        port map(src_arst => rst, dest_clk => clk, dest_arst => dst_reset);

    src_ready <= not reset_hold(7) and not fifo_reset and not wr_busy;
    process(clk,dst_reset)
    begin
        if dst_reset = '1' then
            ready_sync <= (others => '0');
        elsif rising_edge(clk) then
            ready_sync <= ready_sync(1 downto 0) & src_ready;
        end if;
    end process;

    ready <= not dst_reset and ready_sync(2) and not rd_busy;
    rst_out <= not ready;
    wr_en <= activate and src_ready and not full and not rst;
    rd_en <= ready and not empty;
    data_ready <= rd_en;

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
