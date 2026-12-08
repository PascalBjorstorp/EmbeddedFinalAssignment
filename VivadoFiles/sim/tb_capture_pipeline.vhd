----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: tb_capture_pipeline - test
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Testbench of the whole capture pipeline with the real HLS cores: sample_cdc -> compensation -> FIR and IIR ->
--              filter_sync -> decimator -> bram_writer -> BRAM. Raw input samples go in through the slow fetch clock.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Needs the simulation models of the HLS cores and the ring_mem block RAM of the DataHandler_parallel and
-- bramHandling_gesture block designs, and capture_vectors.txt in the working directory.
-- The vector file is made by PCFiles/dataset/testCapture.py from the recorded samples of testDataHandler.py.
-- Per line: input sample, valid (the compensation gives a sample), retain (the decimator keeps it), FIR, IIR,
-- two unused values, compensated sample.
-- Checks: every core gives exactly one pulse per valid sample with the expected value, and every kept sample is
-- in its slot of the BRAM (index, Raw, FIR, IIR) before the count that announces it.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.std_logic_textio.all;
use std.textio.all;
use std.env.all;

entity tb_capture_pipeline is end;
architecture test of tb_capture_pipeline is
    -- Components of the generated IP, with the ports that are used here
    component DataHandler_parallel_inst_0_Compensation_0 is
        port(data_in_ap_vld : in std_logic;
             data_out_ap_vld, status_ap_vld : out std_logic;
             ap_clk, ap_rst : in std_logic;
             data_in : in std_logic_vector(95 downto 0);
             data_out : out std_logic_vector(95 downto 0);
             status : out std_logic_vector(1 downto 0));
    end component;
    component DataHandler_parallel_inst_0_FIR_0 is
        port(data_in : in std_logic_vector(95 downto 0); activate : in std_logic;
             data_out : out std_logic_vector(95 downto 0); data_ready : out std_logic;
             ap_clk, ap_rst : in std_logic);
    end component;
    component DataHandler_parallel_inst_0_IIR_0 is
        port(data_in : in std_logic_vector(95 downto 0); activate : in std_logic;
             data_out : out std_logic_vector(95 downto 0); data_ready : out std_logic;
             ap_clk, ap_rst : in std_logic);
    end component;
    component bramHandling_gesture_inst_0_ring_mem_0 is
        port(clka,rsta,ena : in std_logic; wea : in std_logic_vector(3 downto 0);
             addra,dina : in std_logic_vector(31 downto 0); douta : out std_logic_vector(31 downto 0);
             clkb,rstb,enb : in std_logic; web : in std_logic_vector(3 downto 0);
             addrb,dinb : in std_logic_vector(31 downto 0); doutb : out std_logic_vector(31 downto 0);
             rsta_busy,rstb_busy : out std_logic);
    end component;
    -- Clocks (system, slow IMU fetch clock) and the sample strobe
    signal clk,fetch_clk,activate : std_logic := '0';
    signal rst : std_logic := '1';
    -- Samples at every stage: input, after the FIFO, compensated, FIR, IIR
    signal adc,cdc_data,raw_data,fir_data,iir_data : std_logic_vector(95 downto 0) := (others => '0');
    signal cdc_valid,reset_out,raw_valid,fir_valid,iir_valid : std_logic;
    -- Joined word of filter_sync, decimated word for the writer
    signal joined, decimated : std_logic_vector(319 downto 0);
    signal joined_valid, decimated_valid : std_logic;
    signal fault : std_logic_vector(31 downto 0);
    -- BRAM: write port of the writer, read port of the test
    signal addr,din,read_addr,read_data : std_logic_vector(31 downto 0) := (others => '0');
    signal en,read_en : std_logic := '0';
    signal we : std_logic_vector(3 downto 0);
    -- u: a 32 bit word
    function u(n : natural) return std_logic_vector is
    begin return std_logic_vector(to_unsigned(n,32)); end;
begin
    -- 125 MHz system clock. The fetch clock (5.2 MHz) only runs when reset is released.
    clk <= not clk after 4 ns;
    fetch_clk <= not fetch_clk after 96 ns when rst = '0' else '0';
    -- The capture chain: FIFO to the system clock, compensation, FIR and IIR, join, decimate, write.
    cdc : entity work.sample_cdc port map(fetch_clk,clk,rst,adc,activate,cdc_data,cdc_valid,reset_out);
    comp : DataHandler_parallel_inst_0_Compensation_0 port map(cdc_valid,raw_valid,open,clk,reset_out,cdc_data,raw_data,open);
    fir : DataHandler_parallel_inst_0_FIR_0 port map(raw_data,raw_valid,fir_data,fir_valid,clk,reset_out);
    iir : DataHandler_parallel_inst_0_IIR_0 port map(raw_data,raw_valid,iir_data,iir_valid,clk,reset_out);
    sync : entity work.filter_sync
        port map(clk,reset_out,raw_data,fir_data,iir_data,raw_valid,fir_valid,iir_valid,joined,joined_valid,fault);
    dec : entity work.decimator generic map(FACTOR => 16, DATA_WIDTH => 320)
        port map(clk,reset_out,joined,joined_valid,decimated,decimated_valid);
    writer : entity work.bram_writer generic map(BUFFER_SAMPLES => 256, WORDS_PER_SAMPLE => 10, HEADER_BYTES => 64)
        port map(clk,reset_out,decimated,decimated_valid,addr,din,en,we,fault);
    -- The BRAM: port A is read by the test, port B is written by the writer
    memory : bramHandling_gesture_inst_0_ring_mem_0 port map(clk,'0',read_en,"0000",read_addr,x"00000000",read_data,
                            clk,'0',en,we,addr,din,open,open,open);
    process
        file vectors : text open read_mode is "capture_vectors.txt";
        variable l : line;
        variable x,f,i,r,unused : std_logic_vector(95 downto 0);
        variable valid,retain : integer;
        variable n,filtered,count,base,cycles,rc,fc,ic : natural := 0;
        -- check_word: read one BRAM word and compare it (a read takes two clocks)
        procedure check_word(address : natural; expected : std_logic_vector(31 downto 0)) is
        begin
            wait until falling_edge(clk);
            read_addr <= u(address); read_en <= '1';
            wait until rising_edge(clk); wait until rising_edge(clk); wait for 1 ns;
            assert read_data=expected report "BRAM mismatch at byte " & integer'image(address) &
                " raw input " & integer'image(n) & " got " & to_hstring(read_data) &
                " expected " & to_hstring(expected) severity failure;
            read_en <= '0';
        end;
    begin
        -- Reset, then check the header: count 0, fault 0, magic, capacity 256
        wait for 2 us; rst <= '0'; wait for 20 us;
        check_word(0,u(0)); check_word(4,u(0)); check_word(8,x"494D5531"); check_word(12,u(256));
        while not endfile(vectors) loop
            -- One vector per input sample
            readline(vectors,l);
            hread(l,x); read(l,valid); read(l,retain); hread(l,f); hread(l,i);
            hread(l,unused); hread(l,unused); hread(l,r);
            if valid=1 then
                if filtered=0 then wait for 6 us; end if;
                cycles:=24500;
            else cycles:=400; end if;
            -- Give the sample to the fetch clock domain with one activate pulse
            wait until falling_edge(fetch_clk);
            adc<=x; activate<='1','0' after 192 ns;
            wait until rising_edge(fetch_clk);
            rc:=0;fc:=0;ic:=0;
            -- Run the clocks the cores need and compare their outputs with the vector
            for k in 1 to cycles loop
                wait until rising_edge(clk);
                if raw_valid='1' then
                    rc:=rc+1;
                    assert valid=1 and raw_data=r report "Compensator mismatch" severity failure;
                end if;
                if fir_valid='1' then
                    fc:=fc+1;
                    assert valid=1 and fir_data=f report "FIR mismatch" severity failure;
                end if;
                if iir_valid='1' then
                    ic:=ic+1;
                    assert valid=1 and iir_data=i report "IIR mismatch" severity failure;
                end if;
            end loop;
            -- A valid sample gives one pulse of each core, a calibration sample none
            assert rc=valid and fc=valid and ic=valid report "Missing/duplicate filter pulse" severity failure;
            -- A kept sample: its slot in the BRAM holds index, Raw, FIR and IIR
            if retain=1 then
                base:=64+40*(count mod 256);
                check_word(base,u(filtered));
                for w in 0 to 2 loop
                    check_word(base+4+4*w,r(32*w+31 downto 32*w));
                    check_word(base+16+4*w,f(32*w+31 downto 32*w));
                    check_word(base+28+4*w,i(32*w+31 downto 32*w));
                end loop;
                count:=count+1;
            end if;
            -- Header: the count announces the new slot, no fault
            check_word(0,u(count)); check_word(4,u(0));
            filtered:=filtered+valid; n:=n+1;
        end loop;
        report "PASS: real input " & integer'image(n) & ", complete filtered samples " &
               integer'image(filtered) & ", BRAM tuples " & integer'image(count);
        finish;
    end process;
end architecture;
