----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: network_runner - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Runs the loaded network over one window of 147 samples for Raw, FIR and IIR in turn. The samples are read
--              from the acquisition BRAM and, for networks that want it, normalized on the way.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- No DFX, model identity, frame counter or result ring logic: that is the inference scheduler.
-- run_end is the low byte of the sample count at the end of the window: the window is the 147 slots before slot run_end.
-- Per filter mode (0 Raw, 1 FIR, 2 IIR): START_NN, FEED_WINDOW (147 samples), WAIT_RESULT. After the IIR result
-- the state is COMPLETE and run_done is high. A class above 4 stops the run early and sets run_fault.
-- run_classes holds the three results, 3 bits each: Raw in bits 2..0, FIR in 5..3, IIR in 8..6.
-- A sample is read as three 32 bit words. With run_normalize the sample goes through the normalizer first.
-- Layout of the BRAM: 64 byte header, then one 40 byte slot per sample: an index word and 3 words per filter.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity network_runner is
    port (
        -- clock and reset
        clk, rst : in std_logic;                                  -- synchronous reset, active high

        -- inference scheduler
        run_start, run_abort, run_normalize : in std_logic;       -- start a run / abort it / normalize the samples
        run_end : in std_logic_vector(7 downto 0);                -- slot after the last sample of the window
        run_idle, run_done, run_fault : out std_logic;            -- can start / finished / invalid class
        run_classes : out std_logic_vector(8 downto 0);           -- three classes, Raw FIR IIR, 3 bits each

        -- BRAM through the arbiter
        read_addr : out std_logic_vector(31 downto 0);
        read_request : out std_logic;
        read_grant : in std_logic;                                -- the data is on read_data one clock later
        read_data : in std_logic_vector(31 downto 0);

        -- network (through nn_isolation and nn_interface)
        nn_start : out std_logic;
        nn_data : out std_logic_vector(95 downto 0);              -- one sample
        nn_valid : out std_logic;
        nn_ready, nn_idle, nn_result_valid : in std_logic;
        nn_class : in std_logic_vector(2 downto 0)
    );
end entity;

architecture Behavioral of network_runner is
    constant WINDOW_SIZE : natural := 147;                          -- samples per window
    type STATE_TYPE is (IDLE,                                       -- wait for run_start
                        START_NN,                                   -- wait until the network is idle and start it
                        FEED_WINDOW,                                -- read the 147 samples and give them to the network
                        WAIT_RESULT,                                -- all samples given, wait for the class
                        COMPLETE);                                  -- all three results are in
    signal current_state, next_state : STATE_TYPE := IDLE;

    signal mode : natural range 0 to 2 := 0;                        -- filter: 0 Raw, 1 FIR, 2 IIR
    signal slot : unsigned(7 downto 0) := (others => '0');          -- BRAM slot of the sample being given
    -- 0..2 read words, 3 wait for normalization, 4 sample ready.
    signal words_read : natural range 0 to 4 := 0;
    signal read_pending : std_logic := '0';                         -- a read is granted, its data comes now
    signal raw_sample, assembled_sample, normal_sample : std_logic_vector(95 downto 0); -- sample as read / being read / normalized
    signal norm_activate, norm_valid : std_logic;
    signal reset_q : std_logic := '1';                              -- reset or abort, registered
    signal sample_valid, sample_taken, last_sample, result_received : std_logic;
    signal invalid_class : std_logic := '0';                        -- the network gave a class above 4
begin
    -- The three words of a sample are shifted in from the top, the first word ends in the low bits.
    assembled_sample <= read_data & raw_sample(95 downto 32);
    -- The normalizer takes the sample when its last word arrives.
    norm_activate <= '1' when current_state = FEED_WINDOW and read_pending = '1'
                         and words_read = 2 and run_normalize = '1' else '0';
    normalization : entity work.normalizer
        port map (clk, reset_q, assembled_sample, norm_activate, normal_sample, norm_valid);

    -- A sample is offered to the network when it is complete; it is taken when the network is ready.
    sample_valid <= '1' when current_state = FEED_WINDOW and words_read = 4
                        and reset_q = '0' else '0';
    sample_taken <= sample_valid and nn_ready;
    last_sample <= '1' when slot = unsigned(run_end)-1 else '0';
    result_received <= '1' when nn_result_valid = '1' and
        (current_state = WAIT_RESULT or (sample_taken = '1' and last_sample = '1')) else '0';

    -- Registers: window position, word counter, results.
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            reset_q <= rst or run_abort;
            if reset_q = '1' then
                current_state <= IDLE;
                mode <= 0; slot <= (others => '0');
                words_read <= 0; read_pending <= '0';
                run_classes <= (others => '0'); invalid_class <= '0';
            else
                current_state <= next_state;
                case current_state is
                    when IDLE =>
                        if run_start = '1' then
                            mode <= 0; invalid_class <= '0';
                        end if;
                    when START_NN =>                                -- the window starts 147 slots before run_end
                        if nn_idle = '1' then
                            slot <= unsigned(run_end)-WINDOW_SIZE;
                            words_read <= 0; read_pending <= '0';
                        end if;
                    when FEED_WINDOW =>                             -- read a word, count it; without normalization the sample is ready after word 3
                        if read_pending = '1' then
                            raw_sample <= assembled_sample;
                            if words_read = 2 and run_normalize = '0' then words_read <= 4;
                            else words_read <= words_read+1; end if;
                            read_pending <= '0';
                        elsif read_grant = '1' then
                            read_pending <= '1';
                        end if;
                        if norm_valid = '1' then words_read <= 4; end if;
                        if sample_taken = '1' then
                            words_read <= 0;
                            slot <= slot+1;
                        end if;
                    when others => null;
                end case;

                -- A result: store the class, go to the next filter. A class above 4 is an error.
                if result_received = '1' then
                    run_classes(3*mode+2 downto 3*mode) <= nn_class;
                    if unsigned(nn_class) > 4 then invalid_class <= '1';
                    elsif mode < 2 then mode <= mode+1; end if;
                end if;
            end if;
        end if;
    end process clocked;

    -- Next state. A result sends the runner to the next filter (START_NN), or to COMPLETE after the IIR or on an error.
    next_state_logic : process(current_state, run_start, nn_idle, sample_taken,
                               last_sample, result_received, nn_class, mode)
    begin
        next_state <= current_state;
        case current_state is
            when IDLE =>
                if run_start = '1' then next_state <= START_NN; end if;
            when START_NN =>
                if nn_idle = '1' then next_state <= FEED_WINDOW; end if;
            when FEED_WINDOW =>
                if sample_taken = '1' and last_sample = '1' then next_state <= WAIT_RESULT; end if;
            when WAIT_RESULT => null;
            when COMPLETE => next_state <= IDLE;
        end case;
        if result_received = '1' then
            if unsigned(nn_class) > 4 or mode = 2 then next_state <= COMPLETE;
            else next_state <= START_NN; end if;
        end if;
    end process next_state_logic;

    -- Start of the network and BRAM reads (one request per word that is not yet read).
    outputs : process(current_state, nn_idle, words_read, read_pending, reset_q)
    begin
        read_request <= '0';
        nn_start <= '0';
        if reset_q = '0' then
            case current_state is
                when START_NN => nn_start <= nn_idle;
                when FEED_WINDOW =>
                    if words_read < 3 and read_pending = '0' then read_request <= '1'; end if;
                when others => null;
            end case;
        end if;
    end process outputs;

    -- 64-byte header, 40-byte slot, index word, then 3 words per filter.
    -- address = 64 + 4 (index word) + 40 * slot + 12 * mode + 4 * word, with 40 * slot = 32 * slot + 8 * slot.
    read_addr <= x"0000" & "00" & std_logic_vector(
        to_unsigned(68,14) + shift_left(resize(slot,14),5) +
        shift_left(resize(slot,14),3) + to_unsigned(12*mode+4*words_read,14));

    -- Outputs. run_idle is only high when a new run can be started.
    nn_data <= normal_sample when run_normalize = '1' else raw_sample;
    nn_valid <= sample_valid;
    run_idle <= nn_idle when current_state = IDLE and reset_q = '0' else '0';
    run_done <= '1' when current_state = COMPLETE else '0';
    run_fault <= invalid_class;
end architecture Behavioral;
