----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026 05:33:31 PM
-- Design Name: 
-- Module Name: imu_sample_sync - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Takes one sample from the fetch clock domain into sysclk: the activate pulse is synchronized,
--              its rising edge makes data_ready and captures the data bus.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- The fetcher holds data_in stable during its whole activate pulse, so the bus needs no synchronizer.
-- Older, single register version of imu_sample_cdc. No block design or script uses it now.
-- 
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity imu_sample_sync is
    Port ( -- fetch clock domain
           data_in : in STD_LOGIC_VECTOR (95 downto 0);       -- one six-axis sample
           activate : in STD_LOGIC;                           -- data_in is valid (asynchronous to sysclk)

           -- system clock domain
           sysclk : in STD_LOGIC;
           rst : in STD_LOGIC;                                -- synchronous, active high
           data_out : out STD_LOGIC_VECTOR (95 downto 0);     -- the captured sample
           data_ready : out STD_LOGIC);                       -- one clock pulse: data_out is a new sample
end imu_sample_sync;

architecture Behavioral of imu_sample_sync is
    signal activate_meta : STD_LOGIC;                      -- first synchronizer flip-flop
    signal activate_sync : STD_LOGIC;                      -- second synchronizer flip-flop
    signal activate_prev : STD_LOGIC;                      -- activate_sync one clock ago, for the edge detect

    -- Synchronizer flip-flops: keep them together and exempt from timing
    attribute ASYNC_REG : string;
    attribute ASYNC_REG of activate_meta, activate_sync : signal is "TRUE";
begin
    -- Synchronizes activate and detects its rising edge.
    process (sysclk)
    begin
        if rising_edge(sysclk) then
            if rst = '1' then
                activate_meta <= '0';
                activate_sync <= '0';
                activate_prev <= '0';
                data_out      <= (others => '0');
                data_ready    <= '0';
            else
                activate_meta <= activate;
                activate_sync <= activate_meta;
                activate_prev <= activate_sync;

                data_ready <= activate_sync and not activate_prev;   -- rising edge of activate

                -- The fetcher holds the bus stable throughout its activate pulse.
                if activate_sync = '1' and activate_prev = '0' then
                    data_out <= data_in;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
