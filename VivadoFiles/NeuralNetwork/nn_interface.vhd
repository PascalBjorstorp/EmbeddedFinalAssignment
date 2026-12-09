----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: nn_interface - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Runs one transaction at a time around a free running streaming HLS network.
--              A transaction starts with nn_start, passes the window samples with nn_valid / nn_ready and ends
--              with the class result of the network.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- The window length and the filter/model order belong to the static network runner.
-- nn_idle is high between transactions and during reset. The HLS network is held in reset with rst.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity nn_interface is
    generic (
        ONE_BASED_CLASS : boolean := false
    );
    port (
        -- clock and reset
        clk, rst : in std_logic;                                  -- synchronous reset, active high

        -- static side (network_runner, through nn_isolation)
        nn_start, nn_valid : in std_logic;                        -- start a transaction / the sample is valid
        nn_ready, nn_idle, nn_result_valid : out std_logic;       -- network takes a sample / no transaction / result is valid
        nn_class : out std_logic_vector(2 downto 0);              -- class number 0..4 of the network

        -- HLS network
        hls_ready, hls_result_valid : in std_logic;               -- network takes a sample / result is valid
        hls_class : in std_logic_vector(2 downto 0);
        hls_valid, hls_reset_n : out std_logic                    -- the sample is valid / network reset, active low
    );
end entity;

architecture Behavioral of nn_interface is
    signal active : std_logic := '0';                               -- a transaction is going on
begin
    -- A transaction starts with nn_start and ends with the result of the network.
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                active <= '0';
            elsif active = '0' then
                active <= nn_start;
            elsif hls_result_valid = '1' then
                active <= '0';
            end if;
        end if;
    end process;
    -- Samples and results only pass during a transaction.
    nn_idle <= not active and not rst;
    nn_ready <= active and hls_ready and not rst;
    hls_valid <= active and nn_valid and not rst;
    nn_result_valid <= active and hls_result_valid and not rst;
    hls_reset_n <= not rst;

    zero_based : if not ONE_BASED_CLASS generate
        nn_class <= hls_class;
    end generate;

    one_based : if ONE_BASED_CLASS generate
        -- Convert the classifier's 1..5 codes; invalid codes still fault in the runner.
        with hls_class select nn_class <=
            "000" when "001",
            "001" when "010",
            "010" when "011",
            "011" when "100",
            "100" when "101",
            "111" when others;
    end generate;
end architecture Behavioral;
