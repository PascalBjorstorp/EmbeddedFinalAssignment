----------------------------------------------------------------------------------
-- Company: SDU
-- Engineer: Thor Kamp Opstrup
-- 
-- Create Date: 09/03/2025 02:40:05 PM
-- Design Name: 
-- Module Name: clock_div - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Divides the clock down to a lower frequency with a 50 % duty cycle. In the IMU fetcher block design it makes the
--              SPI clock for CTRL (DESIRED_FREQ 5 MHz from MAIN_CLK_FREQ 125 MHz, so 125 MHz / (2 * 12) = 5.208 MHz).
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- out_clk toggles every MAIN_CLK_FREQ / (2 * DESIRED_FREQ) input clocks (integer division).
-- The reset is asynchronous for the user, but released in step with clk (xpm_cdc_async_rst). out_clk is low in reset.
-- 
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
library xpm;
use xpm.vcomponents.all;

entity clock_div is
    generic(
        DESIRED_FREQ : integer := 2;                              -- Desired output frequency in Hz
        MAIN_CLK_FREQ : integer := 100_000_000                    -- Frequency of clk in Hz
    );
    Port ( clk : in STD_LOGIC;                                    -- input clock
           rst : in STD_LOGIC;                                    -- reset, active high
           out_clk : out STD_LOGIC);                              -- divided clock
end clock_div;


architecture Behavioral of clock_div is
    constant DIV_FACTOR : integer := MAIN_CLK_FREQ / (2 * DESIRED_FREQ); -- Divide by 2 for 50% duty cycle
    signal counter : natural range 0 to DIV_FACTOR-1 := 0;          -- input clocks since out_clk toggled
    signal local_rst : std_logic;                                   -- reset released in step with clk
    signal s_out_clk : STD_LOGIC := '0';                            -- out_clk
begin


    -- Reset for the counter: asserted at once, released on a clk edge.
    reset_sync : xpm_cdc_async_rst
        generic map(DEST_SYNC_FF => 2, INIT_SYNC_FF => 1, RST_ACTIVE_HIGH => 1)
        port map(src_arst => rst, dest_clk => clk, dest_arst => local_rst);

    -- Counts input clocks and toggles the output every DIV_FACTOR of them.
    process(clk)
    begin
        if rising_edge(clk) then
            if local_rst = '1' then
                counter <= 0;
                s_out_clk <= '0';
            elsif counter = DIV_FACTOR - 1 then
                s_out_clk <= not s_out_clk;
                counter <= 0;
            else
                counter <= counter + 1;
            end if;
        end if;
    end process;

    out_clk <= s_out_clk;

end Behavioral;
