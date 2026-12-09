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
-- Description: Static PL scheduler of the gesture inference. For every new window of 147 samples (the imu_window blocks
--              in network_runner) it has the loaded network run over Raw, FIR and IIR (network_runner), has the DFX
--              controller load the next network, and so gets 3 networks x 3 filters = 9 classes for one frame, which are
--              published together.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - The windows are imu_window blocks in network_runner, no longer slots of the acquisition BRAM
-- Additional Comments:
-- The windows are held empty (window_rst) until DFX is ready. They start with the sample after the first commit seen
-- then, so the first frame ends 147 commits after that one. Each window is read by every network of the frame and then
-- slides on by one sample, so the next frame ends one sample later.
-- Networks (model): 0 geo, 1 direct, 2 snn. Order geo -> direct -> snn, and snn -> direct -> geo for the next frame,
-- so the network that is loaded at the end of a frame is the first of the next one (two loads per frame).
-- The initial RM is GeoCNN (POR_RM 0); cfg_ready indicates that DFX is armed.
-- GEO_TEST: reload GeoCNN after each frame; unavailable network classes are 7.
-- result_bits: bit 31 enabled and DFX ready, 30 busy, 29 fault, 28 late, 27 a frame is published,
--   26..0 the classes, model-major (geo bits 8..0, direct 17..9, snn 26..18), filter-minor (Raw, FIR, IIR), 3 bits each.
-- result_sequence is the index of the last sample of the published frame; result_publish is a one clock pulse.
-- late: a sample was committed while a frame was being processed (the networks are slower than the samples).
-- HALTED (result_fault = 5) on a capture fault, a DFX error, a frame that takes longer than FRAME_TIMEOUT clocks
-- (20.4 ms at 125 MHz), a runner fault, or when a window had no room for a sample (window_overflow).
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity inference_scheduler is
    generic (FRAME_TIMEOUT : positive := 2550000;  -- clocks a frame may take: 20.4 ms at 125 MHz
             GEO_TEST : boolean := false);  -- Geo-only DFX test: reload Geo after each frame
    port (
        -- clock, reset, enable
        clk, rst : in std_logic;  -- synchronous reset, active high

        -- from the BRAM arbiter
        commit_valid : in std_logic;  -- one more sample is complete in the BRAM
        commit_count : in std_logic_vector(31 downto 0);  -- number of complete samples
        capture_fault : in std_logic;  -- the capture chain reported a fault

        -- network runner: its windows, and one transaction that covers Raw, FIR and IIR for the loaded RM
        window_rst : out std_logic;  -- hold the windows empty
        window_ready, window_overflow : in std_logic;  -- all windows are complete / a window lost a sample
        run_start, run_abort, run_normalize : out std_logic;  -- start a run / abort it / normalize the samples
        run_idle, run_done, run_fault : in std_logic;
        run_classes : in std_logic_vector(8 downto 0);  -- Raw, FIR and IIR class, 3 bits each

        -- DFX controller contract: cfg_ready means initial RM and loader ready
        cfg_ready : in std_logic;
        cfg_request : out std_logic;  -- load the network in cfg_target
        cfg_target : out std_logic_vector(1 downto 0);
        cfg_done, cfg_error : in std_logic;

        -- Atomic published frame: model-major, mode-minor, 3 bits per class
        result_bits : out std_logic_vector(31 downto 0);  -- status [31:27], model-major classes [26:0]
        result_sequence : out std_logic_vector(31 downto 0);  -- index of the last sample of the frame
        result_publish : out std_logic := '0';  -- one clock pulse: a new frame is published
        result_fault : out std_logic_vector(31 downto 0) := (others => '0') -- 0 or 5 (halted)
    );
end entity;

architecture Behavioral of inference_scheduler is
    constant WINDOW_SIZE : natural := 147;  -- samples per window

    type STATE_TYPE is (IDLE,  -- wait for a new frame
                        START_NETWORK,  -- wait until the runner is idle and start it
                        WAIT_NETWORK,  -- the runner works on Raw, FIR and IIR
                        REQUEST_LOAD,  -- wait until the runner is idle and ask for the next network
                        WAIT_LOAD,  -- the DFX controller loads it
                        HALTED);  -- error, stays here until reset
    signal current_state, next_state : STATE_TYPE := IDLE;

    signal end_count : unsigned(31 downto 0) := (others => '0'); -- commit count of the last sample of the frame
    signal expected_count : unsigned(31 downto 0) := to_unsigned(1,32); -- the commit count that must come next
    signal commit_q : unsigned(31 downto 0) := (others => '0');  -- last commit count, registered
    signal commit_pending, capture_fault_q, overflow_q : std_logic := '0';  -- commit_valid / capture_fault / window_overflow, registered
    signal windows_on, ascending : std_logic := '0';  -- the windows take samples / the order geo -> snn (else snn -> geo)
    signal model, next_model : natural range 0 to 2 := 0;  -- loaded network / the one to load next
    signal pending_bits, published_bits : std_logic_vector(26 downto 0) := (others => '0'); -- classes being collected / published
    signal frame_valid, late : std_logic := '0';  -- a frame was published / samples arrived during a frame
    signal elapsed : natural range 0 to FRAME_TIMEOUT := 0;  -- clocks since the frame started
    signal last_network, start_frame, new_commit, busy, fault, advance_frame : std_logic;
begin
    busy <= '0' when current_state = IDLE or current_state = HALTED else '1';
    fault <= '1' when current_state = HALTED else '0';
    -- Only the commit with the next expected count is a new sample.
    new_commit <= '1' when commit_pending = '1' and commit_q = expected_count else '0';
    advance_frame <= '1' when current_state = IDLE and next_state = START_NETWORK else '0';
    -- A frame starts when DFX is ready and the windows hold a new window (the windows slide on after every frame).
    start_frame <= '1' when cfg_ready = '1' and window_ready = '1' else '0';
    window_rst <= not windows_on;

    -- Alternate Geo -> Direct -> SNN and SNN -> Direct -> Geo.
    next_model <= 0 when GEO_TEST else 1 when model /= 1 else 2 when ascending = '1' else 0;
    last_network <= '1' when GEO_TEST or (ascending = '1' and model = 2) or
                             (ascending = '0' and model = 0) else '0';

    -- Registers: windows, frame end, frame timer, result collection.
    clocked : process(clk)
        variable classes : std_logic_vector(26 downto 0);  -- all classes of the frame, with the new ones added
    begin
        if rising_edge(clk) then
            result_publish <= '0';
            if rst = '1' then
                current_state <= IDLE;
                end_count <= (others => '0');
                expected_count <= to_unsigned(1,32);
                commit_q <= (others => '0'); commit_pending <= '0'; capture_fault_q <= '0'; overflow_q <= '0';
                windows_on <= '0'; ascending <= '0';
                model <= 0;
                frame_valid <= '0'; late <= '0'; elapsed <= 0;
                pending_bits <= (others => '0'); published_bits <= (others => '0');
                result_sequence <= (others => '0');
            else
                current_state <= next_state;
                -- A commit is registered first, then it is checked against the expected count.
                commit_pending <= commit_valid;
                capture_fault_q <= capture_fault;
                overflow_q <= window_overflow;
                if commit_valid = '1' then commit_q <= unsigned(commit_count); end if;

                -- A new sample. The first one after DFX is ready releases the windows: the samples are written to the
                -- windows a few clocks before they are committed, so the windows start with the next sample and the
                -- first window ends WINDOW_SIZE commits after this one.
                -- A sample that comes while a frame is being processed is late.
                if new_commit = '1' then
                    expected_count <= commit_q+1;
                    if windows_on = '0' and cfg_ready = '1' then
                        windows_on <= '1';
                        end_count <= commit_q+WINDOW_SIZE;
                    end if;
                    if busy = '1' then late <= '1'; end if;
                end if;

                -- Time of the frame so far, saturating at FRAME_TIMEOUT.
                if busy = '0' then elapsed <= 0;
                elsif elapsed < FRAME_TIMEOUT then elapsed <= elapsed+1; end if;

                case current_state is
                    when IDLE =>  -- a frame starts: choose the order of the networks
                        if advance_frame = '1' then
                            if model = 0 then ascending <= '1';
                            else ascending <= '0'; end if;
                        end if;
                    when WAIT_NETWORK =>  -- a network is done: add its 9 classes; after the last network the frame is published
                        if run_done = '1' and next_state /= HALTED then
                            classes := pending_bits;
                            if GEO_TEST then classes := (others => '1'); end if;  -- the other two networks are not there: class 7
                            classes(9*model+8 downto 9*model) := run_classes;
                            pending_bits <= classes;
                            if last_network = '1' then
                                published_bits <= classes;
                                result_publish <= '1';
                                result_sequence <= std_logic_vector(end_count-1);
                                end_count <= end_count+1;  -- the windows slide on by one sample
                                frame_valid <= '1';
                            end if;
                        end if;
                    when WAIT_LOAD =>  -- the next network is loaded
                        if cfg_done = '1' then model <= next_model; end if;
                    when others => null;
                end case;
            end if;
        end if;
    end process clocked;

    -- Next state. Frame: IDLE -> START_NETWORK -> WAIT_NETWORK -> (REQUEST_LOAD -> WAIT_LOAD -> START_NETWORK) -> ... -> IDLE.
    next_state_logic : process(current_state, start_frame,
                               run_idle, run_done, run_fault,
                               cfg_done, last_network, capture_fault_q, overflow_q, busy, elapsed, cfg_error)
    begin
        next_state <= current_state;
        case current_state is
            when IDLE =>
                if start_frame = '1' then next_state <= START_NETWORK; end if;
            when START_NETWORK =>
                if run_idle = '1' then next_state <= WAIT_NETWORK; end if;
            when WAIT_NETWORK =>  -- after the last network of the frame go back to IDLE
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

        -- Errors: capture fault, DFX error, a window that lost a sample or a frame that takes too long.
        if capture_fault_q = '1' or cfg_error = '1' or overflow_q = '1' or
           (busy = '1' and elapsed = FRAME_TIMEOUT) then
            next_state <= HALTED;
        end if;
    end process next_state_logic;

    run_start <= run_idle when current_state = START_NETWORK and rst = '0' else '0';
    cfg_request <= run_idle when current_state = REQUEST_LOAD and rst = '0' else '0';

    -- The geo network takes the samples as they are, the other two get normalized samples.
    run_normalize <= '0' when model = 0 else '1';
    run_abort <= fault;
    cfg_target <= std_logic_vector(to_unsigned(next_model,2));
    result_fault <= x"00000005" when fault = '1' else x"00000000";
    result_bits <= cfg_ready & busy & fault & late & frame_valid & published_bits;
end architecture Behavioral;
