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
-- Description: 
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- 
----------------------------------------------------------------------------------


library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

-- Uncomment the following library declaration if using
-- arithmetic functions with Signed or Unsigned values
--use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity clock_div is
    generic(
        DESIRED_FREQ : integer := 2; -- Desired output frequency in Hz
        MAIN_CLK_FREQ : integer := 100_000_000 -- 12 MHz
    );
    Port ( clk : in STD_LOGIC;
           rst : in STD_LOGIC;
           out_clk : out STD_LOGIC);
end clock_div;


architecture Behavioral of clock_div is
    constant DIV_FACTOR : integer := MAIN_CLK_FREQ / (2 * DESIRED_FREQ); -- Divide by 2 for 50% duty cycle
    signal counter : integer := 0;
    signal s_out_clk : STD_LOGIC := '0';
begin


    process(clk, rst)
    begin
        if rst = '1' then
            counter <= 0;
            s_out_clk <= '0';
        elsif rising_edge(clk) then
            if counter = DIV_FACTOR - 1 then
                s_out_clk <= not s_out_clk;
                counter <= 0;
            else
                counter <= counter + 1;
            end if;
        end if;
    end process;

    out_clk <= s_out_clk;

end Behavioral;
