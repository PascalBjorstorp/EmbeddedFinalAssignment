----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: inference_scheduler - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Static PL scheduler of the gesture inference. For every new window of 147 samples in the acquisition BRAM
--              it has the loaded network run over Raw, FIR and IIR (network_runner), has the DFX controller load the next
--              network, and so gets 3 networks x 3 filters = 9 classes for one frame, which are published together.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- No sample RAM: the samples stay in the acquisition BRAM (a ring of 256 slots).
-- Each frame has one fixed end count for all 9 predictions. The next frame ends one sample later.
-- Networks (model): 0 geo, 1 direct, 2 snn. Order geo -> direct -> snn, and snn -> direct -> geo for the next frame,
-- so the network that is loaded at the end of a frame is the first of the next one (two loads per frame).
-- cfg_initial_model is the network loaded after reset: 00 geo or 10 snn, anything else halts the first frame.
-- GEO_TEST: only the geo network is loaded, there is no reconfiguration and the other two read as class 7.
-- result_bits: bit 31 enabled and DFX ready, 30 busy, 29 fault, 28 late, 27 a frame is published,
--   26..0 the classes, model-major (geo bits 8..0, direct 17..9, snn 26..18), filter-minor (Raw, FIR, IIR), 3 bits each.
-- result_sequence is the index of the last sample of the published frame; result_publish is a one clock pulse.
-- late: a sample was committed while a frame was being processed (the networks are slower than the samples).
-- HALTED (result_fault = 5) on a capture fault, a DFX error, a frame that takes longer than FRAME_TIMEOUT clocks
-- (20.4 ms at 125 MHz), a runner fault, or when the window is about to be overwritten (more than 109 newer samples).
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity inference_scheduler is
    generic (FRAME_TIMEOUT : positive := 2550000;                 -- clocks a frame may take: 20.4 ms at 125 MHz
             GEO_TEST : boolean := false);                        -- only the geo network, no reconfiguration
    port (
        -- clock, reset, enable
        clk, rst : in std_logic;                                  -- synchronous reset, active high
        enable : in std_logic;                                    -- from the PS: run the inference

        -- from the BRAM arbiter
        commit_valid : in std_logic;                              -- one more sample is complete in the BRAM
        commit_count : in std_logic_vector(31 downto 0);          -- number of complete samples
        capture_fault : in std_logic;                             -- the capture chain reported a fault

        -- network runner: one transaction covers Raw, FIR and IIR for the loaded RM
        run_start, run_abort, run_normalize : out std_logic;      -- start a run / abort it / normalize the samples
        run_end : out std_logic_vector(7 downto 0);               -- slot after the last sample of the window
        run_idle, run_done, run_fault : in std_logic;
        run_classes : in std_logic_vector(8 downto 0);            -- Raw, FIR and IIR class, 3 bits each

        -- DFX controller contract: cfg_ready means initial RM and loader ready
        cfg_ready : in std_logic;
        cfg_initial_model : in std_logic_vector(1 downto 0);      -- network loaded after reset
        cfg_request : out std_logic;                              -- load the network in cfg_target
        cfg_target : out std_logic_vector(1 downto 0);
        cfg_done, cfg_error : in std_logic;

        -- Atomic published frame: model-major, mode-minor, 3 bits per class
        result_bits : out std_logic_vector(31 downto 0);          -- status and classes (see Additional Comments)
        result_sequence : out std_logic_vector(31 downto 0);      -- index of the last sample of the frame
        result_publish : out std_logic := '0';                    -- one clock pulse: a new frame is published
        result_fault : out std_logic_vector(31 downto 0) := (others => '0') -- 0 or 5 (halted)
    );
end entity;

architecture Behavioral of inference_scheduler is
    constant WINDOW_SIZE : natural := 147;                          -- samples per window
    constant MAX_AGE : natural := 256-WINDOW_SIZE;                  -- newer samples the ring can take before the window is overwritten

    type STATE_TYPE is (IDLE,                                       -- wait for a new frame
                        START_NETWORK,                              -- wait until the runner is idle and start it
                        WAIT_NETWORK,                               -- the runner works on Raw, FIR and IIR
                        REQUEST_LOAD,                               -- wait until the runner is idle and ask for the next network
                        WAIT_LOAD,                                  -- the DFX controller loads it
                        HALTED);                                    -- error, stays here until reset
    signal current_state, next_state : STATE_TYPE := IDLE;

    signal count, end_count, next_count : unsigned(31 downto 0) := (others => '0'); -- samples committed / count at the end of the frame / of the next one
    signal expected_count : unsigned(31 downto 0) := to_unsigned(1,32); -- the commit count that must come next
    signal commit_q : unsigned(31 downto 0) := (others => '0');     -- last commit count, registered
    signal commit_pending, capture_fault_q : std_logic := '0';      -- commit_valid / capture_fault, registered
    signal backlog : natural range 0 to MAX_AGE+1 := 0;             -- samples committed after the end of the frame, saturating
    signal history_ready, ascending : std_logic := '0';             -- 147 samples are in / the order geo -> snn (else snn -> geo)
    signal model, next_model : natural range 0 to 2 := 0;           -- loaded network / the one to load next
    signal pending_bits, published_bits : std_logic_vector(26 downto 0) := (others => '0'); -- classes being collected / published
    signal frame_valid, late : std_logic := '0';                    -- a frame was published / samples arrived during a frame
    signal elapsed : natural range 0 to FRAME_TIMEOUT := 0;         -- clocks since the frame started
    signal last_network, start_frame, new_commit, busy, fault, advance_frame : std_logic;
begin
    busy <= '0' when current_state = IDLE or current_state = HALTED else '1';
    fault <= '1' when current_state = HALTED else '0';
    -- Only the commit with the next expected count is a new sample.
    new_commit <= '1' when commit_pending = '1' and commit_q = expected_count else '0';
    -- The first frame ends at the samples committed now, every later one a sample after the one before.
    next_count <= count when frame_valid = '0' else end_count+1;
    advance_frame <= '1' when current_state = IDLE and next_state = START_NETWORK else '0';
    -- A frame starts when everything is ready and there is a new window: the first one, or one with a newer sample.
    start_frame <= '1' when enable = '1' and cfg_ready = '1' and history_ready = '1'
                        and (frame_valid = '0' or backlog /= 0) else '0';

    -- Alternate Geo -> Direct -> SNN and SNN -> Direct -> Geo.
    next_model <= 0 when GEO_TEST else 1 when model /= 1 else 2 when ascending = '1' else 0;
    last_network <= '1' when GEO_TEST or (ascending = '1' and model = 2) or
                             (ascending = '0' and model = 0) else '0';

    -- Registers: sample count, window age, frame timer, result collection.
    clocked : process(clk)
        variable classes : std_logic_vector(26 downto 0);           -- all classes of the frame, with the new ones added
    begin
        if rising_edge(clk) then
            result_publish <= '0';
            if rst = '1' then
                current_state <= IDLE;
                count <= (others => '0'); end_count <= (others => '0');
                expected_count <= to_unsigned(1,32);
                commit_q <= (others => '0'); commit_pending <= '0'; capture_fault_q <= '0';
                history_ready <= '0'; ascending <= '0'; backlog <= 0;
                model <= 0;
                frame_valid <= '0'; late <= '0'; elapsed <= 0;
                pending_bits <= (others => '0'); published_bits <= (others => '0');
                result_sequence <= (others => '0');
            else
                current_state <= next_state;
                -- A commit is registered first, then it is checked against the expected count.
                commit_pending <= commit_valid;
                capture_fault_q <= capture_fault;
                if commit_valid = '1' then commit_q <= unsigned(commit_count); end if;

                -- A new sample: count it. The first 147 samples make the first window.
                -- A sample that comes while a frame is being processed is late.
                if new_commit = '1' then
                    count <= commit_q;
                    expected_count <= commit_q+1;
                    if commit_q = WINDOW_SIZE then history_ready <= '1'; end if;
                    if busy = '1' then late <= '1'; end if;
                end if;

                -- Saturating window age; avoids a wide subtraction in the FSM.
                if advance_frame = '1' and frame_valid = '0' then
                    if new_commit = '1' then backlog <= 1; else backlog <= 0; end if;
                elsif advance_frame = '1' then
                    if new_commit = '0' then backlog <= backlog-1; end if;
                elsif new_commit = '1' and backlog < MAX_AGE+1 then
                    backlog <= backlog+1;
                end if;

                -- Time of the frame so far, saturating at FRAME_TIMEOUT.
                if busy = '0' then elapsed <= 0;
                elsif elapsed < FRAME_TIMEOUT then elapsed <= elapsed+1; end if;

                case current_state is
                    when IDLE =>                                    -- a frame starts: fix its end, and choose the order of the networks
                        if advance_frame = '1' then
                            end_count <= next_count;
                            if frame_valid = '0' then
                                model <= to_integer(unsigned(cfg_initial_model));
                                ascending <= not cfg_initial_model(1);
                            elsif model = 0 then ascending <= '1';
                            else ascending <= '0'; end if;
                        end if;
                    when WAIT_NETWORK =>                            -- a network is done: add its 9 classes; after the last network the frame is published
                        if run_done = '1' and next_state /= HALTED then
                            classes := pending_bits;
                            if GEO_TEST then classes := (others => '1'); end if;   -- the other two networks are not there: class 7
                            classes(9*model+8 downto 9*model) := run_classes;
                            pending_bits <= classes;
                            if last_network = '1' then
                                published_bits <= classes;
                                result_publish <= '1';
                                result_sequence <= std_logic_vector(end_count-1);
                                frame_valid <= '1';
                            end if;
                        end if;
                    when WAIT_LOAD =>                               -- the next network is loaded
                        if cfg_done = '1' then model <= next_model; end if;
                    when others => null;
                end case;
            end if;
        end if;
    end process clocked;

    -- Next state. Frame: IDLE -> START_NETWORK -> WAIT_NETWORK -> (REQUEST_LOAD -> WAIT_LOAD -> START_NETWORK) -> ... -> IDLE.
    next_state_logic : process(current_state, start_frame, backlog, frame_valid,
                               cfg_initial_model, run_idle, run_done, run_fault,
                               cfg_done, last_network, capture_fault_q, busy, elapsed, cfg_error)
    begin
        next_state <= current_state;
        case current_state is
            when IDLE =>                                            -- halt if the window is already too old or the first network is not valid
                if start_frame = '1' then
                    if (frame_valid = '1' and backlog > MAX_AGE) or
                       (frame_valid = '0' and cfg_initial_model /= "00" and cfg_initial_model /= "10") then
                        next_state <= HALTED;
                    else
                        next_state <= START_NETWORK;
                    end if;
                end if;
            when START_NETWORK =>
                if run_idle = '1' then next_state <= WAIT_NETWORK; end if;
            when WAIT_NETWORK =>                                    -- after the last network of the frame go back to IDLE
                if run_done = '1' then
                    if run_fault = '1' then next_state <= HALTED;
                    elsif last_network = '1' and not GEO_TEST then next_state <= IDLE;
                    else next_state <= REQUEST_LOAD; end if;
                end if;
            when REQUEST_LOAD =>
                if run_idle = '1' then next_state <= WAIT_LOAD; end if;
            when WAIT_LOAD =>
                if cfg_done = '1' then
                    if GEO_TEST then next_state <= IDLE; else next_state <= START_NETWORK; end if;
                end if;
            when HALTED => null;
        end case;

        -- Errors: capture fault, DFX error, a frame that takes too long or a window that is about to be overwritten.
        if capture_fault_q = '1' or cfg_error = '1' or (busy = '1' and
           (elapsed = FRAME_TIMEOUT or backlog >= MAX_AGE)) then
            next_state <= HALTED;
        end if;
    end process next_state_logic;

    -- Start of a run and a load request, once the runner is idle.
    outputs : process(current_state, run_idle, rst)
    begin
        run_start <= '0';
        cfg_request <= '0';
        if rst = '0' then
            case current_state is
                when START_NETWORK => run_start <= run_idle;
                when REQUEST_LOAD => cfg_request <= run_idle;
                when others => null;
            end case;
        end if;
    end process outputs;

    -- The geo network takes the samples as they are, the other two get normalized samples.
    run_end <= std_logic_vector(end_count(7 downto 0));
    run_normalize <= '0' when model = 0 else '1';
    run_abort <= fault;
    cfg_target <= std_logic_vector(to_unsigned(next_model,2));
    result_fault <= x"00000005" when fault = '1' else x"00000000";
    result_bits <= (enable and cfg_ready) & busy & fault & late & frame_valid & published_bits;
end architecture Behavioral;
