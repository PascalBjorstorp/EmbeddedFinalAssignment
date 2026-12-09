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
-- Revision 0.03 - Fix the network window length at 147 samples.
-- Additional Comments:
-- No DFX, model identity, frame counter or result ring logic: that is the inference scheduler.
-- sample_data is the word of the BRAM writer: an index word, then the Raw, FIR and IIR sample of 96 bit each (GX GY GZ
-- AX AY AZ, low to high). Each imu_window stores the samples of its filter and offers a complete window (stride 1).
-- The scheduler holds the windows in reset (window_rst) until it is armed, so that they start at a known sample.
-- A window is read once per network (three reads) and then slides on by one sample. The network is free running:
-- the samples are offered with ready/valid and its class comes back with nn_result_valid, no start handshake.
-- Per filter mode (0 Raw, 1 FIR, 2 IIR): FEED_WINDOW (147 samples), WAIT_RESULT. After the IIR result
-- the state is COMPLETE and run_done is high.
-- run_classes holds the three results, 3 bits each: Raw in bits 2..0, FIR in 5..3, IIR in 8..6.
-- With run_normalize the sample goes through the normalizer first and stays in the window until the network took it.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity network_runner is
    port (
        -- clock and reset
        clk, rst : in std_logic;  -- synchronous reset, active high

        -- samples, as written to the BRAM: index, then Raw, FIR and IIR
        sample_data : in std_logic_vector(319 downto 0);
        sample_valid : in std_logic;  -- a new sample

        -- inference scheduler
        window_rst : in std_logic;  -- hold the windows empty
        window_ready : out std_logic;  -- a complete tuple window is available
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
    constant WINDOW_SIZE : positive := 147;
    type STATE_TYPE is (IDLE,  -- wait for run_start
                        FEED_WINDOW,  -- give the 147 samples of the window to the network
                        WAIT_RESULT,  -- all samples given, wait for the class
                        COMPLETE);  -- all three results are in
    signal state : STATE_TYPE := IDLE;

    signal window_data : std_logic_vector(287 downto 0);
    signal window_valid : std_logic;
    signal windows_rst : std_logic;

    signal mode : natural range 0 to 2 := 0;  -- filter: 0 Raw, 1 FIR, 2 IIR
    signal fed : natural range 0 to WINDOW_SIZE-1 := 0;  -- samples of this window that the network has taken
    signal raw_sample, normal_sample : std_logic_vector(95 downto 0);  -- sample of the window / normalized
    signal normalizing, normal_ready : std_logic := '0';  -- the normalizer works on the sample / has finished it
    signal norm_activate, norm_valid : std_logic;
    signal offered, sample_taken, last_sample, result_received : std_logic;
begin
    -- Store Raw, FIR and IIR together; each pass uses one filter.
    windows_rst <= rst or window_rst;
    window : entity work.imu_window
        generic map (G_NUM_CHANNELS => 18, G_WINDOW_SIZE => WINDOW_SIZE, G_PASSES => 9)   -- Raw, FIR, IIR for each of the three networks
        port map (clk => clk, rst => windows_rst,
                  data_in => sample_data(319 downto 32), valid_in => sample_valid, ready_in => open,
                  data_out => window_data, valid_out => window_valid, ready_out => sample_taken);
    window_ready <= window_valid;

    with mode select raw_sample <=
        window_data(95 downto 0)    when 0,
        window_data(191 downto 96)  when 1,
        window_data(287 downto 192) when 2;
    normalization : entity work.normalizer
        port map (clk, rst, raw_sample, norm_activate, normal_sample, norm_valid);
    -- The normalizer takes the sample once; it is offered to the network when the normalizer has finished it.
    norm_activate <= '1' when state = FEED_WINDOW and run_normalize = '1'
                         and window_valid = '1' and normalizing = '0' and normal_ready = '0' else '0';

    -- A sample is offered to the network when it is complete; it is taken when the network is ready.
    offered <= '1' when state = FEED_WINDOW and
                        ((run_normalize = '0' and window_valid = '1') or normal_ready = '1') else '0';
    sample_taken <= offered and nn_ready;
    last_sample <= '1' when fed = WINDOW_SIZE-1 else '0';
    result_received <= '1' when nn_result_valid = '1' and
        (state = WAIT_RESULT or (sample_taken = '1' and last_sample = '1')) else '0';

    -- Registers: filter, sample counter, normalizer handshake, results.
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= IDLE;
                mode <= 0; fed <= 0;
                normalizing <= '0'; normal_ready <= '0';
                run_classes <= (others => '0');
            else
                case state is
                    when IDLE =>
                        if run_start = '1' then state <= FEED_WINDOW; end if;
                    when FEED_WINDOW =>
                        if sample_taken = '1' and last_sample = '1' then state <= WAIT_RESULT; end if;
                    when WAIT_RESULT => null;
                    when COMPLETE => state <= IDLE;
                end case;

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
                    if mode = 2 then
                        mode <= 0;
                        state <= COMPLETE;
                    else
                        mode <= mode+1;
                        state <= FEED_WINDOW;
                    end if;
                end if;
            end if;
        end if;
    end process clocked;

    nn_data <= normal_sample when run_normalize = '1' else raw_sample;
    nn_valid <= offered;
    run_done <= '1' when state = COMPLETE else '0';
end architecture Behavioral;
