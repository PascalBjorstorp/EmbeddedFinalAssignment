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

entity imu_sample_sync is
    Port ( data_in : in STD_LOGIC_VECTOR (95 downto 0);
           activate : in STD_LOGIC;
           sysclk : in STD_LOGIC;
           rst : in STD_LOGIC;
           data_out : out STD_LOGIC_VECTOR (95 downto 0);
           data_ready : out STD_LOGIC);
end imu_sample_sync;

architecture Behavioral of imu_sample_sync is
    signal activate_meta : STD_LOGIC;
    signal activate_sync : STD_LOGIC;
    signal activate_prev : STD_LOGIC;

    attribute ASYNC_REG : string;
    attribute ASYNC_REG of activate_meta, activate_sync : signal is "TRUE";
begin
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

                data_ready <= activate_sync and not activate_prev;

                -- The fetcher holds the bus stable throughout its activate pulse.
                if activate_sync = '1' and activate_prev = '0' then
                    data_out <= data_in;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
