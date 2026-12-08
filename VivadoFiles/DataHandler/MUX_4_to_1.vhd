----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: MUX_4_to_1 - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Chooses one of four sample streams with the two filter switches: no processing, FIR, IIR or compensation only.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- sel = SW1 & SW0: 00 data_in1, 01 data_in2 (FIR), 10 data_in3 (IIR), 11 data_in4 (compensation only).
-- filtered_ready is high only when the FIR or IIR stream is selected and ready.
-- Not used by any block design or script at the moment; MUX_3_to_1 is the one in use.
-- 
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity MUX_4_to_1 is
    port (
        sel            : in  STD_LOGIC_VECTOR(1 downto 0);       -- filter switches: SW1 & SW0

        -- the four streams
        data_in1       : in  STD_LOGIC_VECTOR(95 downto 0);      -- no compensation or filtering
        data_ready1    : in  STD_LOGIC;
        data_in2       : in  STD_LOGIC_VECTOR(95 downto 0);      -- FIR
        data_ready2    : in  STD_LOGIC;
        data_in3       : in  STD_LOGIC_VECTOR(95 downto 0);      -- IIR
        data_ready3    : in  STD_LOGIC;
        data_in4       : in  STD_LOGIC_VECTOR(95 downto 0);      -- compensation only
        data_ready4    : in  STD_LOGIC;

        -- the selected stream
        data_out       : out STD_LOGIC_VECTOR(95 downto 0);
        data_ready_out : out STD_LOGIC;
        filtered_ready : out STD_LOGIC                           -- the selected stream is a filtered one and is ready
    );
end MUX_4_to_1;

architecture Behavioral of MUX_4_to_1 is
begin
    filtered_ready <= data_ready2 when sel = "01" else data_ready3 when sel = "10" else '0';
    -- Combinational selection of the stream and its ready flag.
    process (sel, data_in1, data_ready1, data_in2, data_ready2,
             data_in3, data_ready3, data_in4, data_ready4)
    begin
        case sel is
            when "00" =>  -- Both off: No compensation or filtering
                data_out       <= data_in1;
                data_ready_out <= data_ready1;
            when "01" =>  -- SW0 on: FIR
                data_out       <= data_in2;
                data_ready_out <= data_ready2;

            when "10" =>  -- SW1 on: IIR
                data_out       <= data_in3;
                data_ready_out <= data_ready3;

            when "11" =>  -- Both on: Only compensation
                data_out       <= data_in4;
                data_ready_out <= data_ready4;

            when others =>  -- not reachable for a two bit select, but a std_logic_vector has more values
                data_out       <= (others => '0');
                data_ready_out <= '0';
        end case;
    end process;
end Behavioral;
