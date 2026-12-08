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
-- cfg_target: 00 geo, 01 direct, 10 snn. Anything else (11) is an error.
-- triggers: one hardware trigger per network, bit 0 geo, bit 1 direct, bit 2 snn.
-- States: DISARMED (waiting for armed), IDLE (a network is loaded), REQUEST_LOAD (trigger given, waiting for
-- the controller to decouple), WAIT_LOAD (loading, waiting for the new network), COMPLETE, HALTED.
-- A capture reset, a disarm, an event error or a load that takes longer than LOAD_TIMEOUT clocks (10 ms at
-- 125 MHz) send the block to HALTED, because the loaded network is then unknown. Only rst leaves HALTED.
-- The partition is isolated (isolate, partition_rst) in every state except IDLE and COMPLETE.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity dfx_control is
    generic (LOAD_TIMEOUT : positive := 1250000);                 -- clocks a load may take: 10 ms at 125 MHz
    port (
        -- clock and reset
        clk, rst : in std_logic;                                  -- synchronous reset, active high

        -- from the PS and the capture chain
        capture_rst, armed : in std_logic;                        -- capture chain was reset / the PS has armed the slot

        -- load request from the inference scheduler
        cfg_request : in std_logic;                               -- load the network in cfg_target
        cfg_target : in std_logic_vector(1 downto 0);             -- 00 geo, 01 direct, 10 snn
        cfg_ready, cfg_done, cfg_error : out std_logic;           -- can take a request / load finished / halted

        -- DFX Controller
        triggers : out std_logic_vector(2 downto 0);              -- hardware trigger per network
        rm_decouple, rm_resetn, event_error : in std_logic;       -- controller is decoupling / partition reset (low = reset) / error event

        -- reconfigurable partition
        isolate, partition_rst : out std_logic                    -- cut the partition off from the static logic / hold it in reset
    );
end entity;

architecture Behavioral of dfx_control is
    type STATE_TYPE is (DISARMED, IDLE, REQUEST_LOAD, WAIT_LOAD, COMPLETE, HALTED);
    signal current_state, next_state : STATE_TYPE := DISARMED;
    signal target : std_logic_vector(1 downto 0);                   -- network being loaded
    signal elapsed : natural range 0 to LOAD_TIMEOUT := 0;          -- clocks spent in REQUEST_LOAD and WAIT_LOAD
    signal slot_ready, isolated : std_logic;                        -- the network is coupled and out of reset / the partition is cut off
begin
    -- The network can be used when the controller is not decoupling it and has released its reset.
    slot_ready <= not rm_decouple and rm_resetn;

    -- State register. Also keeps the requested target and counts the load time.
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                current_state <= DISARMED;
                target <= "00";
                elapsed <= 0;
            else
                current_state <= next_state;
                if current_state = IDLE and cfg_request = '1' then
                    target <= cfg_target;
                end if;
                if current_state = REQUEST_LOAD or current_state = WAIT_LOAD then
                    if elapsed < LOAD_TIMEOUT then elapsed <= elapsed+1; end if;
                else
                    elapsed <= 0;
                end if;
            end if;
        end if;
    end process clocked;

    -- Next state. Normal sequence: IDLE -> REQUEST_LOAD -> WAIT_LOAD -> COMPLETE -> IDLE.
    next_state_logic : process(current_state, armed, capture_rst, cfg_request,
                               cfg_target, slot_ready, rm_decouple, event_error, elapsed)
    begin
        next_state <= current_state;
        case current_state is
            when DISARMED =>                                        -- wait for the PS
                if armed = '1' and slot_ready = '1' and capture_rst = '0' and event_error = '0' then next_state <= IDLE; end if;
            when IDLE =>                                            -- a request is an error for target 11 or when the network is not ready
                if cfg_request = '1' then
                    if cfg_target = "11" or slot_ready = '0' then next_state <= HALTED;
                    else next_state <= REQUEST_LOAD; end if;
                end if;
            when REQUEST_LOAD =>                                    -- the trigger is given: wait until the controller decouples
                if rm_decouple = '1' then next_state <= WAIT_LOAD; end if;
            when WAIT_LOAD =>                                       -- wait until the new network is coupled and out of reset
                if slot_ready = '1' then next_state <= COMPLETE; end if;
            when COMPLETE => next_state <= IDLE;                    -- cfg_done is high in this state
            when HALTED => null;                                    -- only a reset leaves this state
        end case;

        -- Capture reset after arming cannot assume that GeoCNN is still loaded.
        -- Require a new full configuration before resuming.
        if current_state /= DISARMED and
           (armed = '0' or capture_rst = '1' or event_error = '1' or elapsed = LOAD_TIMEOUT) then
            next_state <= HALTED;
        end if;
    end process next_state_logic;

    -- One hardware trigger for the whole REQUEST_LOAD state, chosen by the target.
    outputs : process(current_state, target, rst)
    begin
        triggers <= "000";
        if current_state = REQUEST_LOAD and rst = '0' then
            case target is
                when "00" => triggers <= "001";
                when "01" => triggers <= "010";
                when "10" => triggers <= "100";
                when others => null;
            end case;
        end if;
    end process outputs;

    -- Decouple before the hardware trigger, and keep isolated on any error.
    isolated <= '0' when (current_state = IDLE or current_state = COMPLETE) and
                         slot_ready = '1' and armed = '1' and capture_rst = '0' and rst = '0' and event_error = '0'
                else '1';
    isolate <= isolated;
    partition_rst <= isolated;
    cfg_ready <= not isolated;                                      -- high while the network is loaded and coupled: a request can be sent
    cfg_done <= '1' when current_state = COMPLETE and isolated = '0' else '0';
    cfg_error <= '1' when current_state = HALTED else '0';
end architecture Behavioral;
