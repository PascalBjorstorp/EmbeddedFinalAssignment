----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: decimator - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Retain every 16th valid six-axis sample.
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

entity decimator is
    generic (
        FACTOR : positive := 16
    );
    port (
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in  std_logic_vector(95 downto 0);
        activate   : in  std_logic;
        data_out   : out std_logic_vector(95 downto 0);
        data_ready : out std_logic
    );
end decimator;

architecture Behavioral of decimator is
    signal count : natural range 0 to FACTOR-1 := 0;
begin
    process(clk)
    begin
        if rising_edge(clk) then
            data_ready <= '0';
            if rst = '1' then
                count <= 0;
                data_out <= (others => '0');
            elsif activate = '1' then
                if count = 0 then
                    data_out <= data_in;
                    data_ready <= '1';
                end if;
                if count = FACTOR-1 then
                    count <= 0;
                else
                    count <= count + 1;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
