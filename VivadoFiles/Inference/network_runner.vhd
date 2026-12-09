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
-- A window is read once per network (NETWORKS reads) and then slides on by one sample. The network is free running:
-- the samples are offered with ready/valid and its class comes back with nn_result_valid, no start handshake.
-- Per filter mode (0 Raw, 1 FIR, 2 IIR): FEED_WINDOW (147 samples), WAIT_RESULT. After the IIR result
-- the state is COMPLETE and run_done is high.
-- run_classes holds the three results, 3 bits each: Raw in bits 2..0, FIR in 5..3, IIR in 8..6.
-- With run_normalize the sample goes through the normalizer first and stays in the window until the network took it.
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
        window_ready : out std_logic;  -- all three windows are complete
        run_start, run_normalize : in std_logic;  -- start a run / normalize the samples
        run_done : out std_logic;  -- finished
        run_classes : out std_logic_vector(8 downto 0);  -- three classes, Raw FIR IIR, 3 bits each

        -- network
        nn_data : out std_logic_vector(95 downto 0);  -- one sample
        nn_valid : out std_logic;
        nn_ready, nn_result_valid : in std_logic;
        nn_class : in std_logic_vector(2 downto 0)
    );
end entity;

architecture Behavioral of network_runner is
    type STATE_TYPE is (IDLE,  -- wait for run_start
                        FEED_WINDOW,  -- give the 147 samples of the window to the network
                        WAIT_RESULT,  -- all samples given, wait for the class
                        COMPLETE);  -- all three results are in
    signal current_state, next_state : STATE_TYPE := IDLE;

    -- The three windows: Raw, FIR, IIR.
    type sample_array is array (0 to 2) of std_logic_vector(95 downto 0);
    signal window_data : sample_array;  -- the sample each window offers
    signal window_valid, window_take : std_logic_vector(2 downto 0);  -- offered / taken
    signal windows_rst : std_logic;

    signal mode : natural range 0 to 2 := 0;  -- filter: 0 Raw, 1 FIR, 2 IIR
    signal fed : natural range 0 to WINDOW_SIZE-1 := 0;  -- samples of this window that the network has taken
    signal raw_sample, normal_sample : std_logic_vector(95 downto 0);  -- sample of the window / normalized
    signal normalizing, normal_ready : std_logic := '0';  -- the normalizer works on the sample / has finished it
    signal norm_activate, norm_valid : std_logic;
    signal offered, sample_taken, last_sample, result_received : std_logic;
begin
    -- One window per filter; each stores the samples of its filter, taken from the word of the BRAM writer.
    windows_rst <= rst or window_rst;
    windows : for m in 0 to 2 generate
        window : entity work.imu_window
            generic map (G_WINDOW_SIZE => WINDOW_SIZE, G_PASSES => NETWORKS)
            port map (clk => clk, rst => windows_rst,
                      data_in => sample_data(32*(3*m+4)-1 downto 32*(3*m+1)), valid_in => sample_valid,
                      ready_in => open,
                      data_out => window_data(m), valid_out => window_valid(m), ready_out => window_take(m));
        window_take(m) <= sample_taken when mode = m else '0';
    end generate;
    window_ready <= '1' when window_valid = "111" else '0';

    -- The sample of the window that is being run stays at the window output until the network took it.
    raw_sample <= window_data(mode);
    normalization : entity work.normalizer
        port map (clk, rst, raw_sample, norm_activate, normal_sample, norm_valid);
    -- The normalizer takes the sample once; it is offered to the network when the normalizer has finished it.
    norm_activate <= '1' when current_state = FEED_WINDOW and run_normalize = '1'
                         and window_valid(mode) = '1' and normalizing = '0' and normal_ready = '0' else '0';

    -- A sample is offered to the network when it is complete; it is taken when the network is ready.
    offered <= '1' when current_state = FEED_WINDOW and
                        ((run_normalize = '0' and window_valid(mode) = '1') or normal_ready = '1') else '0';
    sample_taken <= offered and nn_ready;
    last_sample <= '1' when fed = WINDOW_SIZE-1 else '0';
    result_received <= '1' when nn_result_valid = '1' and
        (current_state = WAIT_RESULT or (sample_taken = '1' and last_sample = '1')) else '0';

    -- Registers: filter, sample counter, normalizer handshake, results.
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                current_state <= IDLE;
                mode <= 0; fed <= 0;
                normalizing <= '0'; normal_ready <= '0';
                run_classes <= (others => '0');
            else
                current_state <= next_state;

                -- Count the samples of the window; the normalizer works on one sample at a time.
                if sample_taken = '1' then
                    if last_sample = '1' then fed <= 0; else fed <= fed+1; end if;
                end if;
                if norm_activate = '1' then normalizing <= '1'; end if;
                if norm_valid = '1' then normalizing <= '0'; normal_ready <= '1'; end if;
                if sample_taken = '1' then normal_ready <= '0'; end if;

                -- A result: store the class, go to the next filter (after the IIR back to the Raw one).
                if result_received = '1' then
                    run_classes(3*mode+2 downto 3*mode) <= nn_class;
                    if mode = 2 then mode <= 0; else mode <= mode+1; end if;
                end if;
            end if;
        end if;
    end process clocked;

    -- Next state. A result sends the runner to the next filter (FEED_WINDOW), or to COMPLETE after the IIR.
    next_state_logic : process(current_state, run_start, sample_taken, last_sample, result_received, mode)
    begin
        next_state <= current_state;
        case current_state is
            when IDLE =>
                if run_start = '1' then next_state <= FEED_WINDOW; end if;
            when FEED_WINDOW =>
                if sample_taken = '1' and last_sample = '1' then next_state <= WAIT_RESULT; end if;
            when WAIT_RESULT => null;
            when COMPLETE => next_state <= IDLE;
        end case;
        if result_received = '1' then
            if mode = 2 then next_state <= COMPLETE;
            else next_state <= FEED_WINDOW; end if;
        end if;
    end process next_state_logic;

    nn_data <= normal_sample when run_normalize = '1' else raw_sample;
    nn_valid <= offered;
    run_done <= '1' when current_state = COMPLETE else '0';
end architecture Behavioral;
