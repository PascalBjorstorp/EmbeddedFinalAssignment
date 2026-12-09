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
-- Description: Keeps one valid sample out of every FACTOR (16) and drops the rest.
--              The first valid sample after reset is the one that is kept.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - Fix 16x decimation and pass the 320-bit tuple on the valid edge.
-- Additional Comments:
-- data_ready is a one clock pulse, high together with the new data_out.
-- data_out holds the last kept sample between the pulses.
-- DATA_WIDTH is 96 for one six-axis sample and 320 for the joined Raw/FIR/IIR word.
-- The PC tools read FACTOR from this file (PCFiles/dataset/imu_hardware_settings.py): keep the generics in the
-- form 'name : positive := value'.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity decimator is
    port (
        -- clock and reset
        clk        : in  std_logic;
        rst        : in  std_logic;  -- synchronous, active high

        -- input
        data_in    : in  std_logic_vector(319 downto 0);
        activate   : in  std_logic;  -- data_in holds a new valid sample

        -- output
        data_out   : out std_logic_vector(319 downto 0);
        data_ready : out std_logic  -- data_out carries a new retained sample
    );
end decimator;

architecture Behavioral of decimator is
    constant FACTOR : positive := 16;
    signal count : natural range 0 to FACTOR-1 := 0;
begin
    data_out <= data_in;
    data_ready <= '1' when rst = '0' and activate = '1' and count = 0 else '0';

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                count <= 0;
            elsif activate = '1' then
                if count = FACTOR-1 then count <= 0;
                else count <= count + 1; end if;
            end if;
        end if;
    end process;
end Behavioral;
