library ieee;
use ieee.std_logic_1164.all;

entity snn_class_index is
    port (
        prediction : in std_logic_vector(2 downto 0);
        class_index : out std_logic_vector(2 downto 0)
    );
end entity;

architecture rtl of snn_class_index is
begin
    -- The standalone SNN uses labels 1..5. The DFX class bus uses indices 0..4.
    -- Leave invalid predictions outside that range so the runner reports a fault.
    with prediction select class_index <=
        "000" when "001",
        "001" when "010",
        "010" when "011",
        "011" when "100",
        "100" when "101",
        "111" when others;
end architecture;
