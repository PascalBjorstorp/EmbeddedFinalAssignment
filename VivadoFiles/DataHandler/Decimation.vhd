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
    generic (
        FACTOR : positive := 16;                                  -- keep one sample out of FACTOR
        DATA_WIDTH : positive := 96                               -- width of one sample
    );
    port (
        -- clock and reset
        clk        : in  std_logic;
        rst        : in  std_logic;                               -- synchronous, active high

        -- input
        data_in    : in  std_logic_vector(DATA_WIDTH-1 downto 0);
        activate   : in  std_logic;                               -- data_in holds a new valid sample

        -- output
        data_out   : out std_logic_vector(DATA_WIDTH-1 downto 0); -- the last kept sample
        data_ready : out std_logic                                -- one clock pulse: data_out is a new sample
    );
end decimator;

architecture Behavioral of decimator is
    signal count : natural range 0 to FACTOR-1 := 0;                -- valid samples seen since the last kept one
begin
    -- Counts the valid samples. Sample 0 of every FACTOR is passed on, the others are skipped.
    process(clk)
    begin
        if rising_edge(clk) then
            data_ready <= '0';
            if rst = '1' then
                count <= 0;
                data_out <= (others => '0');
            elsif activate = '1' then
                if count = 0 then                                   -- keep this sample
                    data_out <= data_in;
                    data_ready <= '1';
                end if;
                if count = FACTOR-1 then                            -- wrap around after the last skipped sample
                    count <= 0;
                else
                    count <= count + 1;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
