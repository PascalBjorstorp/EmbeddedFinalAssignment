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
    component imu_compensate is
        port(data_in_ap_vld, ap_start : in std_logic;
             ap_done, ap_idle, ap_ready : out std_logic;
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
    signal cdc_valid,reset_out,raw_valid,fir_valid,iir_valid,comp_done,ready,overflow : std_logic;
    signal hold_fifo, inject_overflow : std_logic := '0';
    signal accepted_count, done_count, raw_count : natural := 0;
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
    cdc : entity work.sample_cdc port map(fetch_clk,clk,rst,adc,activate,cdc_data,cdc_valid,reset_out,ready and not hold_fifo,overflow);
    comp : imu_compensate port map(
        ap_clk=>clk,ap_rst=>reset_out,ap_start=>'1',ap_done=>comp_done,ap_idle=>open,ap_ready=>open,
        data_in_ap_vld=>cdc_valid,data_in=>cdc_data,data_out_ap_vld=>raw_valid,data_out=>raw_data,
        status=>open,status_ap_vld=>open);
    fir : DataHandler_parallel_inst_0_FIR_0 port map(raw_data,raw_valid,fir_data,fir_valid,clk,reset_out);
    iir : DataHandler_parallel_inst_0_IIR_0 port map(raw_data,raw_valid,iir_data,iir_valid,clk,reset_out);
    sync : entity work.filter_sync
        port map(clk,reset_out,raw_data,fir_data,iir_data,raw_valid,fir_valid,iir_valid,joined,joined_valid,fault,cdc_valid,comp_done,overflow,ready);
    dec : entity work.decimator generic map(FACTOR => 16, DATA_WIDTH => 320)
        port map(clk,reset_out,joined,joined_valid,decimated,decimated_valid);
    writer : entity work.bram_writer generic map(BUFFER_SAMPLES => 256, WORDS_PER_SAMPLE => 10, HEADER_BYTES => 64)
        port map(clk,reset_out,decimated,decimated_valid,addr,din,en,we,fault);
    -- The BRAM: port A is read by the test, port B is written by the writer
    memory : bramHandling_gesture_inst_0_ring_mem_0 port map(clk,'0',read_en,"0000",read_addr,x"00000000",read_data,
                            clk,'0',en,we,addr,din,open,open,open);
    -- Producer never waits for the consumer: calibration bursts and 48 us sample pairs.
    process
        file vectors : text open read_mode is "capture_vectors.txt";
        variable l : line;
        variable x : std_logic_vector(95 downto 0);
        variable n : natural := 0;
        procedure send_sample(value : std_logic_vector(95 downto 0)) is
        begin
            wait until falling_edge(fetch_clk);
            adc<=value; activate<='1','0' after 192 ns;
            wait until rising_edge(fetch_clk);
        end;
    begin
        wait for 2 us; rst <= '0'; wait for 22 us;
        while not endfile(vectors) loop
            readline(vectors,l); hread(l,x);
            send_sample(x);
            if n<784 then
                if n mod 64 < 3 then wait for 192 ns;
                else wait for 12 us; end if;
            elsif n mod 2=0 then wait for 48 us;
            else wait for 400 us; end if;
            n:=n+1;
        end loop;
        wait until inject_overflow='1';
        for k in 1 to 32 loop send_sample(x); wait for 192 ns; end loop;
        wait;
    end process;
    process(clk)
    begin
        if rising_edge(clk) then
            if reset_out='1' then accepted_count<=0;done_count<=0;raw_count<=0;
            else
                if cdc_valid='1' then accepted_count<=accepted_count+1;end if;
                if comp_done='1' then done_count<=done_count+1;end if;
                if raw_valid='1' then raw_count<=raw_count+1;end if;
                assert accepted_count>=done_count and accepted_count-done_count<=1
                    report "Compensator input overlap" severity failure;
            end if;
        end if;
    end process;
    process
        file vectors : text open read_mode is "capture_vectors.txt";
        variable l : line;
        variable x,f,i,r,unused : std_logic_vector(95 downto 0);
        variable valid,retain : integer;
        variable n,filtered,count,base : natural := 0;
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
        wait for 20 us;
        check_word(0,u(0)); check_word(4,u(0)); check_word(8,x"494D5531"); check_word(12,u(256));
        while not endfile(vectors) loop
            readline(vectors,l);
            hread(l,x); read(l,valid); read(l,retain); hread(l,f); hread(l,i);
            hread(l,unused); hread(l,unused); hread(l,r);
            if valid=0 then
                wait until rising_edge(clk) and comp_done='1' for 1 ms;
                assert comp_done='1' and raw_valid='0' report "Calibration missing completion" severity failure;
            else
                wait until rising_edge(clk) and joined_valid='1' for 1 ms;
                assert joined_valid='1' report "Missing joined output" severity failure;
                assert joined = i & f & r & u(filtered) report "Joined output mismatch at input " & integer'image(n) severity failure;
                wait for 250 ns;
            end if;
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
            if valid=1 then check_word(0,u(count)); check_word(4,u(0)); end if;
            filtered:=filtered+valid; n:=n+1;
        end loop;
        wait for 1 ms;
        assert accepted_count=n and done_count=n and raw_count=filtered and fault=u(0)
            report "Sample count or fault mismatch" severity failure;
        hold_fifo<='1'; inject_overflow<='1';
        wait for 50 us;
        assert overflow='1' and fault=u(6) and ready='0' severity failure;
        check_word(4,u(6));
        report "PASS: real input " & integer'image(n) & ", complete filtered samples " &
               integer'image(filtered) & ", BRAM tuples " & integer'image(count) & ", burst handling and overflow fault verified";
        finish;
    end process;
end architecture;
