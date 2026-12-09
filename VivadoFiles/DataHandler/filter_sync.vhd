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
--
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity filter_sync is
    port (
        -- clock and reset
        clk, rst : in std_logic;  -- synchronous reset, active high

        -- outputs of the compensation (Raw), FIR and IIR cores
        raw_data, fir_data, iir_data : in std_logic_vector(95 downto 0);
        raw_valid, fir_valid, iir_valid : in std_logic;

        -- joined result
        data_out : out std_logic_vector(319 downto 0);  -- index & Raw & FIR & IIR
        data_ready : out std_logic;  -- one clock pulse: data_out is a new joined sample

        -- handshake with the compensation core and the sample FIFO
        sample_accepted, comp_done : in std_logic; -- core took a sample / core finished
        input_ready : out std_logic  -- nothing outstanding: the next sample may be taken
    );
end entity;

architecture rtl of filter_sync is
    type state_t is (WAIT_INPUT,  -- nothing outstanding, waiting for the core to take a sample
                     WAIT_COMP,  -- sample taken, waiting for the compensated sample
                     WAIT_FILTERS);  -- Raw sample held, waiting for the FIR and IIR outputs
    signal state : state_t := WAIT_INPUT;
    signal raw_q, fir_q, iir_q : std_logic_vector(95 downto 0);  -- the three samples of the joined word
    signal got_fir, got_iir : std_logic := '0';  -- FIR / IIR output already received
    signal sample_index : unsigned(31 downto 0) := (others => '1');
begin
    -- The next sample may only be taken when nothing is outstanding.
    input_ready <= '1' when state = WAIT_INPUT and rst = '0' else '0';
    -- Low word is the sample index, then Raw, FIR, IIR (three words each).
    data_out <= iir_q & fir_q & raw_q & std_logic_vector(sample_index);

    -- Follows one sample from "accepted" to "all three outputs received".
    process(clk)
    begin
        if rising_edge(clk) then
            data_ready <= '0';
            if rst = '1' then
                state <= WAIT_INPUT;
                sample_index <= (others => '1');
                got_fir <= '0';
                got_iir <= '0';
            else
                case state is
                    when WAIT_INPUT =>
                        if sample_accepted = '1' then state <= WAIT_COMP; end if;
                    when WAIT_COMP =>
                        if raw_valid = '1' then  -- compensated sample arrived: hold it and number it
                            raw_q <= raw_data;
                            sample_index <= sample_index + 1;
                            got_fir <= '0';
                            got_iir <= '0';
                            state <= WAIT_FILTERS;
                        elsif comp_done = '1' then  -- calibration sample: no compensated sample
                            state <= WAIT_INPUT;
                        end if;
                    when WAIT_FILTERS =>
                        -- FIR and IIR may come in either order, and in the same clock.
                        if fir_valid = '1' then fir_q <= fir_data; got_fir <= '1'; end if;
                        if iir_valid = '1' then iir_q <= iir_data; got_iir <= '1'; end if;
                        if (got_fir = '1' or fir_valid = '1') and (got_iir = '1' or iir_valid = '1') then
                            data_ready <= '1';
                            state <= WAIT_INPUT;
                        end if;
                end case;
            end if;
        end if;
    end process;
end architecture;
