----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: tb_capture_chain - test
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Testbench of the capture chain without the IP cores: filter_sync -> decimator (16x) -> bram_writer, with the
--              BRAM modelled as an array. The outputs of the compensation, FIR and IIR cores are driven by the testbench.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Checks: the join of Raw, FIR and IIR in either order, nothing published before all three have come,
-- the 16x decimation, the count committed after the payload, the ring wrap (256 samples) and the header
-- after reset (count 0, fault 0, magic 0x494D5531, capacity 256).
-- Faults: 1 output without a sample, 2 a second input or a double output, 3 a core that never answers,
-- 4 a writer overrun, 6 the sample FIFO overflowed. A calibration sample is acknowledged by comp_done alone.
-- VHDL-2008 (std.env.finish). The test ends with a PASS report.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.env.all;

entity tb_capture_chain is end;
architecture test of tb_capture_chain is
    -- Clock, reset and the stimulus signals (outputs of the cores, handshake of the sample FIFO)
    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    signal raw_valid, fir_valid, iir_valid, accepted, comp_done, overflow : std_logic := '0';
    signal ready : std_logic;                                -- input_ready of filter_sync
    signal raw_data, fir_data, iir_data : std_logic_vector(95 downto 0) := (others => '0');
    -- Joined word of filter_sync and the decimated word for the writer (index, Raw, FIR, IIR)
    signal joined, decimated : std_logic_vector(319 downto 0);
    signal joined_valid, decimated_valid : std_logic;
    signal force_valid : std_logic := '0';                   -- extra write request, to provoke a writer overrun
    signal fault : std_logic_vector(31 downto 0);
    -- Write port of the writer and the BRAM model (16 header words, 256 samples of 10 words)
    signal addr, data : std_logic_vector(31 downto 0);
    signal en : std_logic;
    signal we : std_logic_vector(3 downto 0);
    type ram_t is array(0 to 16+256*10-1) of std_logic_vector(31 downto 0);
    signal ram : ram_t := (others => (others => '0'));
    -- u: a 32 bit word. sample: three words, a made up sample that depends on n.
    function u(n : natural) return std_logic_vector is
    begin return std_logic_vector(to_unsigned(n,32)); end;
    function sample(n : natural) return std_logic_vector is
    begin return u(n+20000) & u(n+10000) & u(n); end;
begin
    -- 125 MHz clock
    clk <= not clk after 4 ns;
    -- Device under test: join, decimate, write. The FIFO timeout is short to keep the simulation fast.
    sync : entity work.filter_sync
        generic map(FILTER_TIMEOUT => 32)
        port map(clk,rst,raw_data,fir_data,iir_data,raw_valid,fir_valid,iir_valid,joined,joined_valid,fault,accepted,comp_done,overflow,ready);
    dec : entity work.decimator generic map(FACTOR => 16, DATA_WIDTH => 320)
        port map(clk,rst,joined,joined_valid,decimated,decimated_valid);
    writer : entity work.bram_writer generic map(BUFFER_SAMPLES => 256, WORDS_PER_SAMPLE => 10, HEADER_BYTES => 64)
        port map(clk,rst,decimated,decimated_valid or force_valid,addr,data,en,we,fault);
    -- BRAM model: every write of the writer must be a whole aligned word
    process(clk)
    begin
        if rising_edge(clk) and en = '1' then
            assert we = "1111" and unsigned(addr) mod 4 = 0 severity failure;
            ram(to_integer(unsigned(addr))/4) <= data;
        end if;
    end process;
    process
        -- Stimulus and checks. tick: one clock. idle: n clocks. reset_dut: reset and check the header.
        -- source: the compensation core takes a sample and gives it back. fir, iir: the outputs of those cores.
        procedure tick is
        begin wait until rising_edge(clk); wait for 1 ns; end;
        procedure idle(n : positive) is
        begin for i in 1 to n loop tick; end loop; end;
        procedure reset_dut is
        begin
            rst <= '1'; raw_valid <= '0'; fir_valid <= '0'; iir_valid <= '0'; accepted <= '0'; comp_done <= '0'; overflow <= '0';
            idle(3); rst <= '0'; idle(6);
            assert ram(0)=u(0) and ram(1)=u(0) and ram(2)=x"494D5531" and ram(3)=u(256) severity failure;
        end;
        procedure source(n : natural) is
        begin
            accepted <= '1'; tick; accepted <= '0';
            raw_data <= sample(n); raw_valid <= '1'; tick; raw_valid <= '0';
        end;
        procedure fir(n : natural) is
        begin fir_data <= sample(n+1000); fir_valid <= '1'; tick; fir_valid <= '0'; end;
        procedure iir(n : natural) is
        begin iir_data <= sample(n+2000); iir_valid <= '1'; tick; iir_valid <= '0'; end;
        variable before_count, expected_count, base : natural := 0;
    begin
        reset_dut;
        -- Normal operation: FIR and IIR in alternating order, every 16th sample ends up in the BRAM
        for n in 0 to 16*257+5 loop
            before_count := expected_count;
            source(n);
            if n mod 2 = 0 then
                idle(2); iir(n); idle(3); fir(n);
            else
                idle(1); fir(n); idle(4); iir(n);
            end if;
            -- Nothing is published before FIR and IIR have both come
            assert ram(0)=u(before_count) report "Published incomplete tuple" severity failure;
            if n mod 16 = 0 then
                idle(5);
                assert ram(0)=u(before_count) report "Counter committed before payload" severity failure;
                idle(12);
                expected_count := expected_count+1;
                base := 16+10*(before_count mod 256);
                assert ram(base)=u(n) report "Incorrect source index" severity failure;
                for ch in 0 to 2 loop
                    assert ram(base+1+ch)=u(n+10000*ch) severity failure;
                    assert ram(base+4+ch)=u(n+1000+10000*ch) severity failure;
                    assert ram(base+7+ch)=u(n+2000+10000*ch) severity failure;
                end loop;
            else idle(2); end if;
            assert ram(0)=u(expected_count) and ram(1)=u(0) report "Incorrect decimation/commit" severity failure;
        end loop;
        -- Every 16th sample, starting with the first, was kept
        assert expected_count=258 severity failure;
        -- A second input before both outputs is an explicit fault, not a wrong pairing.
        source(16*257+6); source(16*257+7); idle(5);
        assert ram(1)=u(2) and ram(0)=u(258) severity failure;
        idle(5); assert en='0' severity failure;
        reset_dut;
        -- A sample that gets no FIR and IIR: timeout (fault 3)
        source(0); idle(39);
        assert ram(1)=u(3) and ram(0)=u(0) severity failure;
        reset_dut;
        -- An output without a sample outstanding (fault 1)
        fir(0); idle(5);
        assert ram(1)=u(1) and ram(0)=u(0) severity failure;
        reset_dut;
        -- A second FIR output for one sample (fault 2)
        source(0); fir(0); fir(0); idle(5);
        assert ram(1)=u(2) and ram(0)=u(0) severity failure;
        reset_dut;
        -- FIR and IIR in the same clock still join, without a fault
        source(0); fir_data <= sample(1000); iir_data <= sample(2000);
        fir_valid <= '1'; iir_valid <= '1'; tick; fir_valid <= '0'; iir_valid <= '0';
        idle(17);
        assert ram(0)=u(1) and ram(1)=u(0) and ram(16)=u(0) severity failure;
        -- An impossible extra write request must be reported, not silently dropped.
        reset_dut;
        source(0); fir(0); iir(0); idle(3);
        force_valid <= '1'; tick; force_valid <= '0';
        idle(18);
        assert ram(0)=u(1) and ram(1)=u(4) report "Writer overrun not detected" severity failure;
        -- Calibration acknowledgement releases the FIFO without a filtered result.
        reset_dut;
        assert ready='1' severity failure;
        accepted <= '1'; tick; accepted <= '0';
        assert ready='0' severity failure;
        comp_done <= '1'; tick; comp_done <= '0';
        assert ready='1' and joined_valid='0' and fault=u(0) severity failure;
        overflow <= '1'; tick; idle(5);
        assert ready='0' and ram(1)=u(6) severity failure;
        report "PASS: join, shared 16x decimation, commit ordering, wrap, reset and fault detection";
        finish;
    end process;
end architecture;
