----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: dfx_control - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Static interface to the AMD DFX Controller (its VSM handles the DDR bitstream reads and the ICAP).
--              Turns a load request (cfg_request, cfg_target) into a hardware trigger, isolates the reconfigurable
--              partition while it is loaded and tells the scheduler when the new network is ready.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- The PS arms the slot once, after programming all three bitstream entries (armed).
-- cfg_target: 00 geo, 01 direct, 10 snn.
-- triggers: one hardware trigger per network, bit 0 geo, bit 1 direct, bit 2 snn.
-- States: DISARMED (waiting for armed), IDLE (a network is loaded), REQUEST_LOAD (trigger given, waiting for
-- the controller to decouple), WAIT_LOAD (loading, waiting for the new network), COMPLETE.
-- The partition is isolated in every state except IDLE and COMPLETE: cfg_ready is low, and with it the partition is held
-- in reset (it drives the reset of the network) and what it says (rp_ready, rp_result_valid) does not reach the runner.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity dfx_control is
    port (
        -- clock and reset
        clk, rst : in std_logic;  -- synchronous reset, active high

        -- from the PS
        armed : in std_logic;  -- the PS has armed the slot

        -- load request from the inference scheduler
        cfg_request : in std_logic;  -- load the network in cfg_target
        cfg_target : in std_logic_vector(1 downto 0);  -- 00 geo, 01 direct, 10 snn
        cfg_ready, cfg_done : out std_logic;  -- the network is loaded and coupled / load finished

        -- DFX Controller
        triggers : out std_logic_vector(2 downto 0);  -- hardware trigger per network
        rm_decouple, rm_resetn : in std_logic;  -- controller is decoupling / partition reset (low = reset)

        -- reconfigurable partition and the runner
        rp_ready, rp_result_valid : in std_logic;  -- the network takes a sample / has a result
        nn_ready, nn_result_valid : out std_logic  -- the same, only while the partition is coupled
    );
end entity;

architecture Behavioral of dfx_control is
    type STATE_TYPE is (DISARMED, IDLE, REQUEST_LOAD, WAIT_LOAD, COMPLETE);
    signal state : STATE_TYPE := DISARMED;
    signal slot_ready, coupled : std_logic;  -- the network is coupled and out of reset / and the state allows its use
begin
    -- The network can be used when the controller is not decoupling it and has released its reset.
    slot_ready <= not rm_decouple and rm_resetn;
    coupled <= '1' when (state = IDLE or state = COMPLETE) and slot_ready = '1' else '0';

    -- Normal sequence: IDLE -> REQUEST_LOAD -> WAIT_LOAD -> COMPLETE -> IDLE.
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= DISARMED;
            else
                case state is
                    when DISARMED =>  -- wait for the PS
                        if armed = '1' and slot_ready = '1' then state <= IDLE; end if;
                    when IDLE =>
                        if cfg_request = '1' then state <= REQUEST_LOAD; end if;
                    when REQUEST_LOAD =>  -- the trigger is given: wait until the controller decouples
                        if rm_decouple = '1' then state <= WAIT_LOAD; end if;
                    when WAIT_LOAD =>  -- wait until the new network is coupled and out of reset
                        if slot_ready = '1' then state <= COMPLETE; end if;
                    when COMPLETE => state <= IDLE;  -- cfg_done is high in this state
                end case;
            end if;
        end if;
    end process;

    triggers <= "001" when state = REQUEST_LOAD and cfg_target = "00" else
                "010" when state = REQUEST_LOAD and cfg_target = "01" else
                "100" when state = REQUEST_LOAD and cfg_target = "10" else "000";

    cfg_ready <= coupled;
    cfg_done <= '1' when state = COMPLETE and slot_ready = '1' else '0';
    nn_ready <= rp_ready and coupled;
    nn_result_valid <= rp_result_valid and coupled;
end architecture Behavioral;
