library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity MUX_4_to_1 is
    port (
        sel            : in  STD_LOGIC_VECTOR(1 downto 0);
        data_in1       : in  STD_LOGIC_VECTOR(95 downto 0);
        data_ready1    : in  STD_LOGIC;
        data_in2       : in  STD_LOGIC_VECTOR(95 downto 0);
        data_ready2    : in  STD_LOGIC;
        data_in3       : in  STD_LOGIC_VECTOR(95 downto 0);
        data_ready3    : in  STD_LOGIC;
        data_in4       : in  STD_LOGIC_VECTOR(95 downto 0);
        data_ready4    : in  STD_LOGIC;
        data_out       : out STD_LOGIC_VECTOR(95 downto 0);
        data_ready_out : out STD_LOGIC;
        filtered_ready : out STD_LOGIC
    );
end MUX_4_to_1;

architecture Behavioral of MUX_4_to_1 is
begin
    filtered_ready <= data_ready2 when sel = "01" else data_ready3 when sel = "10" else '0';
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

            when others =>
                data_out       <= (others => '0');
                data_ready_out <= '0';
        end case;
    end process;
end Behavioral;
