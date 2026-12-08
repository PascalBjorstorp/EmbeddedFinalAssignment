----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: MUX_3_to_1 - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Chooses the Raw, FIR or IIR sample stream with the two filter switches.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- sel = SW1 & SW0: 01 FIR, 10 IIR, anything else Raw (both switches off, or both on).
-- filtered_ready is high only when the FIR or IIR stream is selected and ready.
-- 
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity MUX_3_to_1 is
    port (
        sel            : in  STD_LOGIC_VECTOR(1 downto 0);       -- filter switches: SW1 & SW0

        -- the three streams
        data_in1       : in  STD_LOGIC_VECTOR(95 downto 0);      -- Raw
        data_ready1    : in  STD_LOGIC;
        data_in2       : in  STD_LOGIC_VECTOR(95 downto 0);      -- FIR
        data_ready2    : in  STD_LOGIC;
        data_in3       : in  STD_LOGIC_VECTOR(95 downto 0);      -- IIR
        data_ready3    : in  STD_LOGIC;

        -- the selected stream
        data_out       : out STD_LOGIC_VECTOR(95 downto 0);
        data_ready_out : out STD_LOGIC;
        filtered_ready : out STD_LOGIC                           -- the selected stream is a filtered one and is ready
    );
end MUX_3_to_1;

architecture Behavioral of MUX_3_to_1 is
begin
    filtered_ready <= data_ready2 when sel = "01" else data_ready3 when sel = "10" else '0';
    -- Combinational selection of the stream and its ready flag.
    process (sel, data_in1, data_ready1, data_in2, data_ready2,
             data_in3, data_ready3)
    begin
        case sel is
            when "01" =>  -- SW0 on: FIR
                data_out       <= data_in2;
                data_ready_out <= data_ready2;

            when "10" =>  -- SW1 on: IIR
                data_out       <= data_in3;
                data_ready_out <= data_ready3;

            when others =>  -- Both switches off or both on: raw
                data_out       <= data_in1;
                data_ready_out <= data_ready1;
        end case;
    end process;
end Behavioral;
