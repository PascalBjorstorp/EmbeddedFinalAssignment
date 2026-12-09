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
-- Description: Runs the loaded network over one window of 147 samples for Raw, FIR and IIR in turn. The windows come
--              from three imu_window blocks (one per filter) that take the same samples as the BRAM writer; for networks
--              that want it the samples are normalized on the way.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - The windows come from imu_window blocks instead of reads of the acquisition BRAM
-- Additional Comments:
-- No DFX, model identity, frame counter or result ring logic: that is the inference scheduler.
-- sample_data is the word of the BRAM writer: an index word, then the Raw, FIR and IIR sample of 96 bit each (GX GY GZ
-- AX AY AZ, low to high). Each imu_window stores the samples of its filter and offers a complete window (stride 1).
-- The scheduler holds the windows in reset (window_rst) until it is armed, so that they start at a known sample.
-- A window is read once per network (NETWORKS reads) and then slides on by one sample.
-- Per filter mode (0 Raw, 1 FIR, 2 IIR): START_NN, FEED_WINDOW (147 samples), WAIT_RESULT. After the IIR result
-- the state is COMPLETE and run_done is high. A class above 4 stops the run early and sets run_fault.
-- run_classes holds the three results, 3 bits each: Raw in bits 2..0, FIR in 5..3, IIR in 8..6.
-- With run_normalize the sample goes through the normalizer first and stays in the window until the network took it.
-- window_overflow (sticky until the windows are reset): a sample arrived and a window had no room for it.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity network_runner is
    generic (
        WINDOW_SIZE : positive := 147;  -- samples per window
        NETWORKS : positive := 3  -- networks that read every window before it slides (1 for the Geo-only test)
    );
    port (
        -- clock and reset
        clk, rst : in std_logic;  -- synchronous reset, active high

        -- samples, as written to the BRAM: index, then Raw, FIR and IIR
        sample_data : in std_logic_vector(319 downto 0);
        sample_valid : in std_logic;  -- a new sample

        -- inference scheduler
        window_rst : in std_logic;  -- hold the windows empty
        window_ready, window_overflow : out std_logic;  -- all three windows are complete / a window lost a sample
        run_start, run_abort, run_normalize : in std_logic;  -- start a run / abort it / normalize the samples
        run_idle, run_done, run_fault : out std_logic;  -- can start / finished / invalid class
        run_classes : out std_logic_vector(8 downto 0);  -- three classes, Raw FIR IIR, 3 bits each

        -- network (through nn_isolation and nn_interface)
        nn_start : out std_logic;
        nn_data : out std_logic_vector(95 downto 0);  -- one sample
        nn_valid : out std_logic;
        nn_ready, nn_idle, nn_result_valid : in std_logic;
        nn_class : in std_logic_vector(2 downto 0)
    );
end entity;

architecture Behavioral of network_runner is
    type STATE_TYPE is (IDLE,  -- wait for run_start
                        START_NN,  -- wait until the network is idle and start it
                        FEED_WINDOW,  -- give the 147 samples of the window to the network
                        WAIT_RESULT,  -- all samples given, wait for the class
                        COMPLETE);  -- all three results are in
    signal current_state, next_state : STATE_TYPE := IDLE;

    -- The three windows: Raw, FIR, IIR.
    type sample_array is array (0 to 2) of std_logic_vector(95 downto 0);
    signal window_data : sample_array;  -- the sample each window offers
    signal window_valid, window_take, window_room : std_logic_vector(2 downto 0);  -- offered / taken / room for a new sample
    signal windows_rst : std_logic;
    signal overflow : std_logic := '0';  -- a sample found no room in a window

    signal mode : natural range 0 to 2 := 0;  -- filter: 0 Raw, 1 FIR, 2 IIR
    signal fed : natural range 0 to WINDOW_SIZE-1 := 0;  -- samples of this window that the network has taken
    signal raw_sample, normal_sample : std_logic_vector(95 downto 0);  -- sample of the window / normalized
    signal normalizing, normal_ready : std_logic := '0';  -- the normalizer works on the sample / has finished it
    signal norm_activate, norm_valid : std_logic;
    signal reset_q : std_logic := '1';  -- reset or abort, registered
    signal offered, sample_taken, last_sample, result_received : std_logic;
    signal invalid_class : std_logic := '0';  -- the network gave a class above 4
begin
    -- One window per filter; each stores the samples of its filter, taken from the word of the BRAM writer.
    windows_rst <= rst or window_rst;
    windows : for m in 0 to 2 generate
        window : entity work.imu_window
            generic map (G_WINDOW_SIZE => WINDOW_SIZE, G_PASSES => NETWORKS)
            port map (clk => clk, rst => windows_rst,
                      data_in => sample_data(32*(3*m+4)-1 downto 32*(3*m+1)), valid_in => sample_valid,
                      ready_in => window_room(m),
                      data_out => window_data(m), valid_out => window_valid(m), ready_out => window_take(m));
        window_take(m) <= sample_taken when mode = m else '0';
    end generate;
    window_ready <= '1' when window_valid = "111" else '0';
    window_overflow <= overflow;

    -- The sample of the window that is being run stays at the window output until the network took it.
    raw_sample <= window_data(mode);
    normalization : entity work.normalizer
        port map (clk, reset_q, raw_sample, norm_activate, normal_sample, norm_valid);
    -- The normalizer takes the sample once; it is offered to the network when the normalizer has finished it.
    norm_activate <= '1' when current_state = FEED_WINDOW and reset_q = '0' and run_normalize = '1'
                         and window_valid(mode) = '1' and normalizing = '0' and normal_ready = '0' else '0';

    -- A sample is offered to the network when it is complete; it is taken when the network is ready.
    offered <= '1' when current_state = FEED_WINDOW and reset_q = '0' and
                        ((run_normalize = '0' and window_valid(mode) = '1') or normal_ready = '1') else '0';
    sample_taken <= offered and nn_ready;
    last_sample <= '1' when fed = WINDOW_SIZE-1 else '0';
    result_received <= '1' when nn_result_valid = '1' and
        (current_state = WAIT_RESULT or (sample_taken = '1' and last_sample = '1')) else '0';

    -- A window that has no room for a new sample has lost it: its next window would be wrong.
    overflow_flag : process(clk)
    begin
        if rising_edge(clk) then
            if windows_rst = '1' then overflow <= '0';
            elsif sample_valid = '1' and window_room /= "111" then overflow <= '1'; end if;
        end if;
    end process overflow_flag;

    -- Registers: filter, sample counter, normalizer handshake, results.
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            reset_q <= rst or run_abort;
            if reset_q = '1' then
                current_state <= IDLE;
                mode <= 0; fed <= 0;
                normalizing <= '0'; normal_ready <= '0';
                run_classes <= (others => '0'); invalid_class <= '0';
            else
                current_state <= next_state;
                if current_state = IDLE and run_start = '1' then
                    mode <= 0; invalid_class <= '0';
                end if;

                -- Count the samples of the window; the normalizer works on one sample at a time.
                if sample_taken = '1' then
                    if last_sample = '1' then fed <= 0; else fed <= fed+1; end if;
                end if;
                if norm_activate = '1' then normalizing <= '1'; end if;
                if norm_valid = '1' then normalizing <= '0'; normal_ready <= '1'; end if;
                if sample_taken = '1' then normal_ready <= '0'; end if;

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

    nn_start <= nn_idle when current_state = START_NN and reset_q = '0' else '0';

    -- Outputs. run_idle is only high when a new run can be started.
    nn_data <= normal_sample when run_normalize = '1' else raw_sample;
    nn_valid <= offered;
    run_idle <= nn_idle when current_state = IDLE and reset_q = '0' else '0';
    run_done <= '1' when current_state = COMPLETE else '0';
    run_fault <= invalid_class;
end architecture Behavioral;
