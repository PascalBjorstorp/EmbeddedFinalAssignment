----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: filter_sync - rtl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Joins one compensated (Raw) sample with the matching FIR and IIR outputs into one 320 bit word.
--              The three outputs come from separate cores with different latencies, so one accepted sample is
--              kept outstanding until all three have answered.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- data_out: bits 31..0 sample index, 127..32 Raw, 223..128 FIR, 319..224 IIR (three words each).
-- The index counts the compensated samples only; calibration samples have no Raw output and are not counted.
-- Compensation ap_done (comp_done) also acknowledges a calibration sample.
-- On a protocol error the block stops publishing until reset and puts a code in fault:
--   0x1 an output arrived with no sample outstanding, or in the wrong order
--   0x2 a second sample was accepted, or an output arrived twice, while one was outstanding
--   0x3 a core did not answer within FILTER_TIMEOUT clocks
--   0x6 the sample FIFO overflowed
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity filter_sync is
    generic (FILTER_TIMEOUT : positive := 65536);                 -- clocks to wait for a core before fault 0x3
    port (
        -- clock and reset
        clk, rst : in std_logic;                                  -- synchronous reset, active high

        -- outputs of the compensation (Raw), FIR and IIR cores
        raw_data, fir_data, iir_data : in std_logic_vector(95 downto 0);
        raw_valid, fir_valid, iir_valid : in std_logic;

        -- joined result
        data_out : out std_logic_vector(319 downto 0);            -- index & Raw & FIR & IIR
        data_ready : out std_logic;                               -- one clock pulse: data_out is a new joined sample
        fault : out std_logic_vector(31 downto 0);                -- 0 = fine, else the error code above

        -- handshake with the compensation core and the sample FIFO
        sample_accepted, comp_done, fifo_overflow : in std_logic; -- core took a sample / core finished / FIFO lost a sample
        input_ready : out std_logic                               -- nothing outstanding: the next sample may be taken
    );
end entity;

architecture rtl of filter_sync is
    type state_t is (WAIT_INPUT,                                    -- nothing outstanding, waiting for the core to take a sample
                     WAIT_COMP,                                     -- sample taken, waiting for the compensated sample
                     WAIT_FILTERS,                                  -- Raw sample held, waiting for the FIR and IIR outputs
                     HALTED);                                       -- protocol error, stays here until reset
    signal state : state_t := WAIT_INPUT;
    signal raw_q, fir_q, iir_q : std_logic_vector(95 downto 0);     -- the three samples of the joined word
    signal got_fir, got_iir : std_logic := '0';                     -- FIR / IIR output already received
    signal source_index, sample_index : unsigned(31 downto 0) := (others => '0'); -- next index / index of the held sample
    signal wait_cycles : natural range 0 to FILTER_TIMEOUT-1 := 0;  -- clocks spent waiting for a core
begin
    -- The next sample may only be taken when nothing is outstanding.
    input_ready <= '1' when state = WAIT_INPUT and rst = '0' and fifo_overflow = '0' else '0';
    -- Low word is the sample index, then Raw, FIR, IIR (three words each).
    data_out <= iir_q & fir_q & raw_q & std_logic_vector(sample_index);

    -- Follows one sample from "accepted" to "all three outputs received".
    process(clk)
        variable have_fir, have_iir : boolean;                      -- output received now or earlier
    begin
        if rising_edge(clk) then
            data_ready <= '0';
            if rst = '1' then
                state <= WAIT_INPUT;
                source_index <= (others => '0');
                sample_index <= (others => '0');
                got_fir <= '0';
                got_iir <= '0';
                wait_cycles <= 0;
                fault <= (others => '0');
            elsif fifo_overflow = '1' and state /= HALTED then
                fault <= x"00000006";                               -- FIFO overflow
                state <= HALTED;
            else
                case state is
                    when WAIT_INPUT =>
                        -- No output may arrive while nothing is outstanding.
                        if raw_valid = '1' or fir_valid = '1' or iir_valid = '1' then
                            fault <= x"00000001";
                            state <= HALTED;
                        elsif sample_accepted = '1' then
                            wait_cycles <= 0;
                            state <= WAIT_COMP;
                        end if;
                    when WAIT_COMP =>
                        -- The compensated sample must come first; FIR and IIR work on it.
                        if sample_accepted = '1' then
                            fault <= x"00000002";
                            state <= HALTED;
                        elsif fir_valid = '1' or iir_valid = '1' then
                            fault <= x"00000001";
                            state <= HALTED;
                        elsif raw_valid = '1' then                          -- compensated sample arrived: hold it and number it
                            raw_q <= raw_data;
                            sample_index <= source_index;
                            source_index <= source_index + 1;
                            got_fir <= '0';
                            got_iir <= '0';
                            wait_cycles <= 0;
                            state <= WAIT_FILTERS;
                        elsif comp_done = '1' then
                            -- Calibration completed without producing a compensated sample.
                            state <= WAIT_INPUT;
                        elsif wait_cycles = FILTER_TIMEOUT-1 then
                            fault <= x"00000003";
                            state <= HALTED;
                        else
                            wait_cycles <= wait_cycles+1;
                        end if;
                    when WAIT_FILTERS =>
                        -- FIR and IIR may come in either order, and in the same clock.
                        have_fir := got_fir = '1' or fir_valid = '1';
                        have_iir := got_iir = '1' or iir_valid = '1';
                        if sample_accepted = '1' or raw_valid = '1' or (got_fir = '1' and fir_valid = '1')
                            or (got_iir = '1' and iir_valid = '1') then
                            fault <= x"00000002";
                            state <= HALTED;
                        elsif have_fir and have_iir then                    -- everything is here: publish the joined word
                            if fir_valid = '1' then fir_q <= fir_data; end if;
                            if iir_valid = '1' then iir_q <= iir_data; end if;
                            data_ready <= '1';
                            state <= WAIT_INPUT;
                        elsif wait_cycles = FILTER_TIMEOUT-1 then
                            fault <= x"00000003";
                            state <= HALTED;
                        else                                                -- keep what has arrived and wait for the rest
                            if fir_valid = '1' then fir_q <= fir_data; got_fir <= '1'; end if;
                            if iir_valid = '1' then iir_q <= iir_data; got_iir <= '1'; end if;
                            wait_cycles <= wait_cycles+1;
                        end if;
                    when HALTED => null;                                    -- only a reset leaves this state
                end case;
            end if;
        end if;
    end process;
end architecture;
