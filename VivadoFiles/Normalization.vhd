----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/07/2026
-- Design Name: 
-- Module Name: normalizer - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Fixed-point channel normalization; Q6 input, Q12 output.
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
use ieee.numeric_std.all;

entity normalizer is
    generic (
        MU_AX : integer := 0; MU_AY : integer := 0; MU_AZ : integer := 0;
        MU_GX : integer := 0; MU_GY : integer := 0; MU_GZ : integer := 0;
        K_AX : positive := 1048576; K_AY : positive := 1048576; K_AZ : positive := 1048576;
        K_GX : positive := 1048576; K_GY : positive := 1048576; K_GZ : positive := 1048576
    );
    port (
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in  std_logic_vector(95 downto 0);
        activate   : in  std_logic;
        data_out   : out std_logic_vector(95 downto 0);
        data_ready : out std_logic
    );
end normalizer;

architecture Behavioral of normalizer is
    type int_array is array (0 to 5) of integer;
    constant MU : int_array := (MU_GX,MU_GY,MU_GZ,MU_AX,MU_AY,MU_AZ); -- Input has 6 fractional bits.
    constant K  : int_array := (K_GX,K_GY,K_GZ,K_AX,K_AY,K_AZ); -- Gain has 20 fractional bits.
    type prod_array is array (0 to 5) of signed(48 downto 0);
    signal product : prod_array;
    signal valid_prod : std_logic := '0';

    function to_output(p : signed(48 downto 0)) return std_logic_vector is
        variable y : signed(48 downto 0);
    begin
        if p(p'high) = '1' then
            y := shift_right(p + 8191,14);
        else
            y := shift_right(p + 8192,14); -- Round to 12 fractional bits.
        end if;
        if y > 32767 then
            return x"7FFF";
        elsif y < -32768 then
            return x"8000";
        else
            return std_logic_vector(y(15 downto 0));
        end if;
    end function;
begin
    process(clk)
        variable difference : signed(16 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                valid_prod <= '0';
                data_ready <= '0';
                data_out <= (others => '0');
            else
                valid_prod <= activate;
                data_ready <= valid_prod;
                if activate = '1' then
                    for i in 0 to 5 loop
                        difference := resize(signed(data_in(16*i+15 downto 16*i)),17) - to_signed(MU(i),17);
                        product(i) <= difference * to_signed(K(i),32);
                    end loop;
                end if;
                if valid_prod = '1' then
                    for i in 0 to 5 loop
                        data_out(16*i+15 downto 16*i) <= to_output(product(i));
                    end loop;
                end if;
            end if;
        end if;
    end process;
end Behavioral;
