----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: nn_isolation - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Cuts the reconfigurable partition (the loaded network) off from the static logic while it is being
--              reconfigured. With isolate high every signal in either direction is forced to 0.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Seen from the static side the network is then not idle, not ready and gives no result, so no
-- transaction can start or finish. The partition sees no start, no valid and no data.
-- nn_* is the static side (nn_interface and network_runner), rp_* is the reconfigurable partition.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity nn_isolation is
    port (
        isolate : in std_logic;                                   -- high: cut the partition off (from dfx_control)

        -- static side to partition
        nn_start, nn_valid : in std_logic;
        nn_data : in std_logic_vector(95 downto 0);

        -- partition to static side
        nn_ready, nn_idle, nn_result_valid : out std_logic;
        nn_class : out std_logic_vector(2 downto 0);

        -- partition side: inputs of the partition
        rp_start, rp_valid : out std_logic;
        rp_data : out std_logic_vector(95 downto 0);

        -- partition side: outputs of the partition
        rp_ready, rp_idle, rp_result_valid : in std_logic;
        rp_class : in std_logic_vector(2 downto 0)
    );
end entity;

architecture Behavioral of nn_isolation is
begin
    -- Toward the partition: nothing gets in while it is isolated.
    rp_start <= nn_start and not isolate;
    rp_valid <= nn_valid and not isolate;
    rp_data <= nn_data when isolate = '0' else (others => '0');
    -- Toward the static side: an isolated partition looks busy and gives no result.
    nn_ready <= rp_ready and not isolate;
    nn_idle <= rp_idle and not isolate;
    nn_result_valid <= rp_result_valid and not isolate;
    nn_class <= rp_class when isolate = '0' else "000";
end architecture Behavioral;
