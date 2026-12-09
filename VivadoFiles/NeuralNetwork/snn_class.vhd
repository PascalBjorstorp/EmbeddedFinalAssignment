----------------------------------------------------------------------------------
-- Company:
-- Engineer:
--
-- Create Date: 12/09/2026
-- Design Name:
-- Module Name: snn_class - rtl
-- Project Name:
-- Target Devices:
-- Tool Versions:
-- Description: Converts the one-based SNNClassify prediction (1 idle .. 5 stroke) to the zero-based class of the
--              reconfigurable-module boundary (0 idle .. 4 stroke). Codes outside 1..5 become 7 (unavailable).
--
-- Dependencies:
--
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Combinational; the valid pulse passes the SNN_NN block design unchanged.
--
----------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity snn_class is
    port (
        prediction : in  std_logic_vector(2 downto 0);
        nn_class   : out std_logic_vector(2 downto 0)
    );
end snn_class;

architecture rtl of snn_class is
begin
    nn_class <= std_logic_vector(unsigned(prediction) - 1) when unsigned(prediction) >= 1 and unsigned(prediction) <= 5
                else "111";
end rtl;
