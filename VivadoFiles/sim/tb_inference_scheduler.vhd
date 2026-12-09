----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: tb_inference_scheduler - test
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Testbench of the inference path: the samples go to bram_writer (-> bram_arbiter -> BRAM) and to the imu_window
--              blocks in network_runner; inference_scheduler, dfx_control and nn_isolation complete it, with a model of the
--              reconfigurable network and the BRAM as an array.
--              The same file also holds tb_dfx_control, a testbench of dfx_control alone.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- The model of the network (scoreboard) knows the intended order of networks and filters and checks every
-- transferred 96 bit sample, normalized or not, against the sample that was written: the windows start with the sample
-- after the first commit seen once DFX is armed, and slide on by one sample per frame.
-- Checks: 18 network runs of 147 samples (two frames of 3 networks x 3 filters), 4 reconfigurations with the right
-- hardware trigger, the isolation while loading, ready/valid with back pressure, the result ring (count, magic,
-- capacity, the two published frames), a sample write that collides with a result write, the PS read of the
-- count, the sticky DFX error (result_fault = 5), and a window that loses a sample (window_overflow, halt).
-- tb_dfx_control: arm, trigger, decouple, wait for reset, done pulse, timeout, event error, capture reset and an
-- invalid target (11).
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.env.all;

entity tb_inference_scheduler is end;
architecture test of tb_inference_scheduler is
    -- Clock and control
    signal clk : std_logic := '0';
    signal rst : std_logic := '1';
    -- Sample writer: one 320 bit word per sample (index, Raw, FIR, IIR)
    signal sample_valid : std_logic := '0';
    signal sample_data : std_logic_vector(319 downto 0);
    -- BRAM buses: writer (wa, wd), BRAM port (ba, bd)
    signal wa, wd, ba, bd, commit_count : std_logic_vector(31 downto 0);
    signal we, bwe : std_logic_vector(3 downto 0);
    signal wen, ben, commit, fault : std_logic;
    -- Windows of the runner, and a switch that stops the network from taking samples
    signal window_rst, window_ready, window_overflow : std_logic;
    signal stall : boolean := false;
    -- DFX: requests of the scheduler, state of dfx_control and the signals of the DFX controller that the test drives
    signal cfg_request,cfg_done,cfg_ready,cfg_error : std_logic := '0';
    signal armed, rm_decouple, event_error : std_logic := '0';
    signal rm_resetn : std_logic := '1';
    signal isolate, partition_rst : std_logic;
    signal triggers : std_logic_vector(2 downto 0);
    -- Reconfigurable partition (modelled below) and the network side of the isolation
    signal rp_start, rp_valid, rp_ready, rp_idle, rp_result_valid : std_logic := '0';
    signal rp_data : std_logic_vector(95 downto 0);
    signal rp_class : std_logic_vector(2 downto 0);
    signal cfg_target : std_logic_vector(1 downto 0);
    signal nn_start, nn_valid, nn_ready, nn_idle, nn_result_valid : std_logic := '0';
    signal nn_data : std_logic_vector(95 downto 0);
    signal nn_class : std_logic_vector(2 downto 0);
    signal run_start, run_abort, run_normalize, run_idle, run_done, run_fault : std_logic;
    signal run_classes : std_logic_vector(8 downto 0);
    signal result_bits, result_sequence : std_logic_vector(31 downto 0);
    signal result_publish, result_en, result_grant : std_logic;
    signal result_addr, result_data, result_fault : std_logic_vector(31 downto 0);
    signal result_we : std_logic_vector(3 downto 0);
    -- The result ring starts at byte 10304 of the BRAM
    constant RESULT_BASE : natural := 10304/4;
    -- The first sample of a window: the samples before it were written before DFX was armed
    constant PRE_ARM : natural := 10;
    -- BRAM model: 4096 words
    type ram_t is array(0 to 4095) of std_logic_vector(31 downto 0);
    signal mem : ram_t := (others=>(others=>'0'));
    -- Counters: network runs started, reconfigurations, samples transferred, clocks
    signal starts, configs, transfers, ticks : natural := 0;
    signal ps_data : std_logic_vector(31 downto 0);
    signal result_contention_seen : boolean := false;
    -- Means (Q6) and gains (Q20) of the normalizer, to compute the expected normalized samples
    type ints is array(0 to 5) of integer;
    constant mu : ints := (6,15,3,-2,-12,0);
    constant gain : ints := (24474,25947,21793,277691,583555,298925);
    -- u: a 32 bit word. value: the test sample of a sequence number, filter and channel.
    -- packed: the 96 bit sample, normalized like the normalizer (Q6 to Q12, rounded, saturated) when asked.
    function u(n:natural) return std_logic_vector is
    begin return std_logic_vector(to_unsigned(n,32)); end;
    function value(seq, mode, ch:natural) return integer is
    begin return (integer(seq mod 200)-100)+10*mode+ch; end;
    function packed(seq,mode:natural; normalized:boolean) return std_logic_vector is
        variable d : std_logic_vector(95 downto 0);
        variable x,p : integer;
    begin
        for ch in 0 to 5 loop
            x:=value(seq,mode,ch);
            if normalized then
                p:=(x-mu(ch))*gain(ch);
                if p>=0 then x:=(p+8192)/16384;
                else x:=-((-p+8192)/16384); end if;
                if x>32767 then x:=32767; elsif x< -32768 then x:=-32768; end if;
            end if;
            d(16*ch+15 downto 16*ch):=std_logic_vector(to_signed(x,16));
        end loop;
        return d;
    end;
begin
    -- 125 MHz clock
    clk<=not clk after 4 ns;
    -- Two writers share the BRAM through the arbiter: the samples, and the result ring (byte 10304)
    writer: entity work.bram_writer generic map(256,10,64)
        port map(clk,rst,sample_data,sample_valid,wa,wd,wen,we,x"00000000");
    result_writer: entity work.bram_writer generic map(256,2,16,10304)
        port map(clk,rst,result_bits & result_sequence,result_publish,
                 result_addr,result_data,result_en,result_we,result_fault,result_grant);
    arb: entity work.bram_arbiter
        port map(wa,wd,wen,we,commit,commit_count,fault,ba,bd,ben,bwe,
                 result_addr,result_data,result_en,result_we,result_grant);
    -- The inference path: scheduler, runner (with the windows), DFX control, isolation
    dut: entity work.inference_scheduler
        port map(clk,rst,commit,commit_count,fault,
                 window_rst,window_ready,window_overflow,
                 run_start,run_abort,run_normalize,run_idle,run_done,run_fault,run_classes,
                 cfg_ready,cfg_request,cfg_target,cfg_done,cfg_error,
                 result_bits,result_sequence,result_publish,result_fault);
    runner: entity work.network_runner
        port map(clk,rst,sample_data,sample_valid,window_rst,window_ready,window_overflow,
                 run_start,run_abort,run_normalize,run_idle,run_done,run_fault,run_classes,
                 nn_start,nn_data,nn_valid,nn_ready,nn_idle,nn_result_valid,nn_class);
    dfx: entity work.dfx_control generic map(64)
        port map(clk,rst,'0',armed,cfg_request,cfg_target,cfg_ready,cfg_done,cfg_error,
                 triggers,rm_decouple,rm_resetn,event_error,isolate,partition_rst);
    isolation: entity work.nn_isolation
        port map(isolate,nn_start,nn_valid,nn_data,nn_ready,nn_idle,nn_result_valid,nn_class,
                 rp_start,rp_valid,rp_data,rp_ready,rp_idle,rp_result_valid,rp_class);
    -- Port B writes and independent PS read of committed count on A.
    process(clk)
    begin
        if rising_edge(clk) then
            ticks<=ticks+1;
            ps_data<=mem(0);
            if wen='1' and result_en='1' then
                assert result_grant='0' and ba=wa and bwe=we severity failure;
                result_contention_seen<=true;
            end if;
            if ben='1' and bwe="1111" then mem(to_integer(unsigned(ba(13 downto 2))))<=bd; end if;
        end if;
    end process;
    -- The network is not ready every 7th clock: back pressure on the sample stream
    rp_ready <= '1' when ticks mod 7 /=0 and not stall else '0';
    -- RM deliberately sees no filter/model inputs. Scoreboard independently
    -- knows the intended order, and checks every transferred 96-bit sample.
    process(clk)
        variable model, mode, frame, n, seq, expected_model, cfg_wait : natural := 0;
        variable active : boolean := false;
        variable result_delay : natural := 0;
        variable held : boolean := false;
        variable held_data : std_logic_vector(95 downto 0);
    begin
        if rising_edge(clk) then
            rp_result_valid<='0';
            if rst='1' then
                rp_idle<='1'; rm_decouple<='0'; rm_resetn<='1'; starts<=0; configs<=0; transfers<=0;
                model:=0; active:=false; result_delay:=0; cfg_wait:=0;
            else
                if triggers/="000" and cfg_wait=0 then
                    assert not active and rp_idle='1' and isolate='1' and partition_rst='1' severity failure;
                    if configs mod 4=0 or configs mod 4=2 then expected_model:=1;
                    elsif configs mod 4=1 then expected_model:=2;
                    else expected_model:=0; end if;
                    assert unsigned(triggers)=2**expected_model report "Wrong DFX trigger" severity failure;
                    model:=expected_model; configs<=configs+1; cfg_wait:=10; rm_decouple<='1'; rm_resetn<='0';
                elsif cfg_wait>0 then
                    cfg_wait:=cfg_wait-1;
                    if cfg_wait=2 then rm_decouple<='0'; end if;
                    if cfg_wait=0 then rm_resetn<='1'; end if;
                end if;
                if isolate='1' then
                    assert nn_ready='0' and nn_idle='0' and nn_result_valid='0' and
                           rp_start='0' and rp_valid='0' and rp_data=x"000000000000000000000000"
                           report "Partition isolation failed" severity failure;
                end if;
                if rp_start='1' then
                    assert not active and cfg_wait=0 severity failure;
                    frame:=starts/9; mode:=starts mod 3;
                    if frame mod 2=0 then expected_model:=(starts mod 9)/3;
                    else expected_model:=2-(starts mod 9)/3; end if;
                    assert model=expected_model report "Wrong model sequence" severity failure;
                    n:=0; starts<=starts+1; active:=true; rp_idle<='0';
                end if;
                if held and run_abort='0' then  -- only an abort of the scheduler may take back an offered sample
                    assert rp_valid='1' and rp_data=held_data report "Ready/valid data not held" severity failure;
                end if;
                held:=rp_valid='1' and rp_ready='0';
                if held then held_data:=rp_data; end if;
                if rp_valid='1' and rp_ready='1' then
                    assert active and n<147 severity failure;
                    seq:=PRE_ARM+1+frame+n;
                    assert rp_data=packed(seq,mode,model/=0) report
                        "Incorrect sample: model " & integer'image(model) & " mode " & integer'image(mode) &
                        " sequence " & integer'image(seq) & " got " & to_hstring(rp_data) &
                        " expected " & to_hstring(packed(seq,mode,model/=0)) severity failure;
                    n:=n+1; transfers<=transfers+1;
                    if n=147 then result_delay:=9; end if;
                end if;
                if result_delay>0 then
                    result_delay:=result_delay-1;
                    if result_delay=0 then
                        rp_class<=std_logic_vector(to_unsigned((3*model+mode) mod 5,3));
                        rp_result_valid<='1'; rp_idle<='1'; active:=false;
                    end if;
                end if;
            end if;
        end if;
    end process;
    process
        -- Test sequence: samples before arming, arm, two frames, the result ring, a DFX error, then a window overflow.
        -- write_sample: one sample, then a pause.
        procedure write_sample(seq:natural) is
        begin
            wait until falling_edge(clk);
            sample_data<=packed(seq,2,false)&packed(seq,1,false)&packed(seq,0,false)&u(seq*16);
            sample_valid<='1';
            wait until falling_edge(clk); sample_valid<='0';
            wait for 120 ns;
        end;
        variable expected : std_logic_vector(26 downto 0);
    begin
        -- Reset, then samples before DFX is armed: the windows must ignore them
        wait for 40 ns; rst<='0'; wait for 80 ns;
        for i in 0 to PRE_ARM-1 loop write_sample(i); end loop;
        assert ps_data=u(PRE_ARM) and window_ready='0' report "PS port count mismatch" severity failure;
        -- Arm the DFX slot. The first commit after that starts the windows: its sample is the last that is not in a window
        armed<='1'; wait for 100 ns;
        for i in PRE_ARM to PRE_ARM+146 loop write_sample(i); end loop;
        -- 146 samples are in the window: it is not complete yet
        assert window_ready='0' and starts=0 report "Window complete too early" severity failure;
        write_sample(PRE_ARM+147);
        wait until result_bits(27)='1'; wait for 1 ns;
        assert result_sequence=u(PRE_ARM+147) and starts=9 and configs=2 severity failure;
        for i in 0 to 8 loop expected(3*i+2 downto 3*i):=std_logic_vector(to_unsigned(i mod 5,3)); end loop;
        assert result_bits(26 downto 0)=expected severity failure;
        -- The acquisition writer must also win against a publishing result; this sample makes the second window.
        write_sample(PRE_ARM+148);
        wait until result_sequence=u(PRE_ARM+148); wait for 1 ns;
        assert starts=18 and configs=4 and transfers=18*147 severity failure;
        assert result_bits(26 downto 0)=expected and result_bits(29)='0' severity failure;
        assert ps_data=u(PRE_ARM+149) and result_contention_seen severity failure;
        wait until mem(RESULT_BASE)=u(2); wait for 1 ns;
        assert mem(RESULT_BASE+2)=x"494D5531" and mem(RESULT_BASE+3)=u(256) severity failure;
        assert mem(RESULT_BASE+4)=u(PRE_ARM+147) and mem(RESULT_BASE+6)=u(PRE_ARM+148) severity failure;
        assert mem(RESULT_BASE+5)(26 downto 0)=expected and mem(RESULT_BASE+7)(26 downto 0)=expected severity failure;
        report "PASS: result ring commits and matching window sequences";
        report "PASS: 18 sequential inferences, 4 reconfigurations, 2646 samples from the windows, normalization, writer contention, PS reads";
        -- A DFX error must isolate the partition and stop the scheduler, and stay latched
        event_error<='1'; wait for 24 ns;
        assert cfg_error='1' and isolate='1' and cfg_ready='0' and result_fault=x"00000005"
            report "DFX error not propagated" severity failure;
        event_error<='0'; wait for 24 ns;
        assert cfg_error='1' and isolate='1' report "DFX error not latched" severity failure;
        report "PASS: DFX hardware-trigger sequencing, isolation and sticky error propagation";
        -- A window that has no room for a sample must stop the scheduler: reset, start a frame, let the network take no
        -- samples and write until the windows (512 samples) are full
        rst<='1'; wait for 40 ns; rst<='0'; wait for 80 ns;
        stall<=true;
        for i in 0 to 147 loop write_sample(i); end loop;
        assert starts=1 and window_overflow='0' and result_fault=x"00000000" report "Frame did not start" severity failure;
        for i in 147 to 147+512 loop write_sample(i); end loop;
        wait for 100 ns;
        assert window_overflow='1' and cfg_error='0' and result_fault=x"00000005"
            report "Window overflow not detected" severity failure;
        report "PASS: a window that loses a sample stops the scheduler";
        finish;
    end process;
    process
    begin
        -- Timeout of the whole test
        wait for 2 ms;
        assert false report "Test timeout" severity failure;
    end process;
end architecture;

-- Testbench of dfx_control alone: trigger, decouple, reset and completion, then the error cases
library ieee;
use ieee.std_logic_1164.all;
use std.env.all;
entity tb_dfx_control is end;
architecture test of tb_dfx_control is
    signal clk : std_logic := '0';
    signal rst, capture_rst, armed, request, decouple, error_in : std_logic := '0';
    signal resetn : std_logic := '1';
    signal target : std_logic_vector(1 downto 0) := "01";
    signal ready, done, failed, isolate, partition_rst : std_logic;
    signal triggers : std_logic_vector(2 downto 0);
begin
    clk<=not clk after 4 ns;
    dut: entity work.dfx_control generic map(16)
        port map(clk,rst,capture_rst,armed,request,target,ready,done,failed,
                 triggers,decouple,resetn,error_in,isolate,partition_rst);
    process
        procedure tick is
        begin wait until rising_edge(clk); wait for 1 ns; end;
        procedure boot is
        begin
            rst<='1'; armed<='0'; request<='0'; decouple<='0'; resetn<='1'; capture_rst<='0'; error_in<='0';
            tick; rst<='0'; tick;
            assert ready='0' and isolate='1' and triggers="000" severity failure;
            armed<='1'; tick;
            assert ready='1' and isolate='0' severity failure;
        end;
        procedure start_load is
        begin
            request<='1'; tick; request<='0';
            assert triggers="010" and isolate='1' and partition_rst='1' and done='0' severity failure;
        end;
    begin
        boot; start_load;
        for i in 1 to 3 loop tick; assert done='0' and triggers="010" severity failure; end loop;
        decouple<='1'; resetn<='0'; tick;
        assert triggers="000" and isolate='1' severity failure;
        decouple<='0'; tick;
        assert done='0' and isolate='1' severity failure;
        resetn<='1'; tick;
        assert done='1' and ready='1' and isolate='0' severity failure;
        tick; assert done='0' severity failure;
        boot; start_load;
        for i in 1 to 20 loop tick; end loop;
        assert failed='1' and isolate='1' and done='0' and triggers="000" severity failure;
        boot; start_load; decouple<='1'; tick; error_in<='1'; tick;
        assert failed='1' and isolate='1' and done='0' severity failure;
        boot; capture_rst<='1'; tick;
        assert failed='1' and isolate='1' severity failure;
        capture_rst<='0'; tick; assert failed='1' severity failure;
        boot; target<="11"; request<='1'; tick;
        assert failed='1' and isolate='1' and triggers="000" severity failure;
        report "PASS: arm, trigger, decouple, wait for reset, completion pulse, timeout, configuration error, capture reset, invalid target";
        finish;
    end process;
end architecture;
