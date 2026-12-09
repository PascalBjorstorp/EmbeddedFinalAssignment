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
--              blocks in network_runner; inference_scheduler and dfx_control complete it, with a model of the
--              reconfigurable network and the BRAM as an array.
--              The same file also holds tb_dfx_control, a testbench of dfx_control alone.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - Tie the priority sample writer grant high explicitly.
-- Additional Comments:
-- The model of the network (scoreboard) knows the intended order of networks and filters and checks every
-- transferred 96 bit sample, normalized or not, against the sample that was written: the windows start with the sample
-- after the first commit seen once DFX is armed, and slide on by one sample per frame.
-- Checks: 18 network runs of 147 samples (two frames of 3 networks x 3 filters), 4 reconfigurations with the right
-- hardware trigger, the isolation while loading, ready/valid with back pressure, the result ring (count, magic,
-- capacity, the two published frames), a sample write that collides with a result write and the PS read of the
-- count.
-- tb_dfx_control: arm, trigger, decouple, wait for reset, done pulse and the isolation of ready and result_valid.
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
    signal rst, dfx_rst : std_logic := '1';
    -- Sample writer: one 320 bit word per sample (index, Raw, FIR, IIR)
    signal sample_valid : std_logic := '0';
    signal sample_data : std_logic_vector(319 downto 0);
    -- BRAM buses: writer (wa, wd), BRAM port (ba, bd)
    signal wa, wd, ba, bd, commit_count : std_logic_vector(31 downto 0);
    signal we, bwe : std_logic_vector(3 downto 0);
    signal wen, ben, commit : std_logic;
    -- Windows of the runner
    signal window_rst, window_ready : std_logic;
    -- DFX: requests of the scheduler, state of dfx_control and the signals of the DFX controller that the test drives
    signal cfg_request,cfg_done,cfg_ready : std_logic := '0';
    signal armed, rm_decouple : std_logic := '0';
    signal rm_resetn : std_logic := '1';
    signal triggers : std_logic_vector(2 downto 0);
    -- Reconfigurable partition (modelled below): what it says, and what the runner sees of it through dfx_control
    signal rp_ready, rp_result_valid, rp_reset_n : std_logic := '0';
    signal rp_class : std_logic_vector(2 downto 0);
    signal cfg_target : std_logic_vector(1 downto 0);
    signal nn_valid, nn_ready, nn_result_valid : std_logic := '0';
    signal nn_data : std_logic_vector(95 downto 0);
    signal run_start, run_normalize, run_done : std_logic;
    signal run_classes : std_logic_vector(8 downto 0);
    signal result_bits, result_sequence : std_logic_vector(31 downto 0);
    signal result_publish, result_en, result_grant : std_logic;
    signal result_addr, result_data : std_logic_vector(31 downto 0);
    signal result_we : std_logic_vector(3 downto 0);
    -- The result ring starts at byte 10304 of the BRAM
    constant RESULT_BASE : natural := 10304/4;
    -- The first sample of a window: the samples before it were written before DFX was armed
    constant PRE_ARM : natural := 10;
    signal first_seq : natural := PRE_ARM+1;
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
    function model_at(started : natural; reverse_first : boolean) return natural is
        variable model : natural := (started mod 9)/3;
    begin
        if (started/9 mod 2 = 1) xor reverse_first then model := 2-model; end if;
        return model;
    end function;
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
        port map(clk,rst,sample_data,sample_valid,wa,wd,wen,we,'1');
    result_writer: entity work.bram_writer generic map(256,2,16,10304)
        port map(clk,rst,result_bits & result_sequence,result_publish,
                 result_addr,result_data,result_en,result_we,result_grant);
    arb: entity work.bram_arbiter
        port map(wa,wd,wen,we,commit,commit_count,ba,bd,ben,bwe,
                 result_addr,result_data,result_en,result_we,result_grant);
    -- The inference path: scheduler, runner (with the windows), DFX control
    dut: entity work.inference_scheduler
        port map(clk,rst,commit,commit_count,
                 window_rst,window_ready,
                 run_start,run_normalize,run_done,run_classes,
                 cfg_ready,cfg_request,cfg_target,cfg_done,
                 result_bits,result_sequence,result_publish);
    runner: entity work.network_runner
        port map(clk,rst,sample_data,sample_valid,window_rst,window_ready,
                 run_start,run_normalize,run_done,run_classes,
                 nn_data,nn_valid,nn_ready,nn_result_valid,rp_class);
    dfx: entity work.dfx_control
        port map(clk,dfx_rst,armed,cfg_request,cfg_target,cfg_ready,cfg_done,
                 triggers,rm_decouple,rm_resetn,rp_ready,rp_result_valid,nn_ready,nn_result_valid);
    rp_reset_n <= cfg_ready and not rst;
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
    rp_ready <= '1' when ticks mod 7 /=0 else '0';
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
            if rp_reset_n='0' then
                active:=false; result_delay:=0; held:=false;
            end if;
            if rst='1' then
                starts<=0; configs<=0; transfers<=0;
            else
                if triggers/="000" and cfg_wait=0 then
                    assert not active and cfg_ready='0' severity failure;
                    expected_model:=model_at(starts,first_seq=1);
                    assert unsigned(triggers)=2**expected_model report "Wrong DFX trigger" severity failure;
                    model:=expected_model; configs<=configs+1; cfg_wait:=10; rm_decouple<='1'; rm_resetn<='0';
                elsif cfg_wait>0 then
                    cfg_wait:=cfg_wait-1;
                    if cfg_wait=2 then rm_decouple<='0'; end if;
                    if cfg_wait=0 then rm_resetn<='1'; end if;
                end if;
                if cfg_ready='0' then
                    assert nn_ready='0' and nn_result_valid='0' and nn_valid='0'
                           report "Partition isolation failed" severity failure;
                end if;
                if held then
                    assert nn_valid='1' and nn_data=held_data report "Ready/valid data not held" severity failure;
                end if;
                held:=nn_valid='1' and rp_ready='0';
                if held then held_data:=nn_data; end if;
                if nn_valid='1' and rp_ready='1' then
                    if not active then  -- the first sample of a window starts a run
                        assert cfg_wait=0 severity failure;
                        frame:=starts/9; mode:=starts mod 3;
                        expected_model:=model_at(starts,first_seq=1);
                        assert model=expected_model report "Wrong model sequence" severity failure;
                        n:=0; starts<=starts+1; active:=true;
                    end if;
                    assert n<147 severity failure;
                    seq:=first_seq+frame+n;
                    assert nn_data=packed(seq,mode,model/=0) report
                        "Incorrect sample: model " & integer'image(model) & " mode " & integer'image(mode) &
                        " sequence " & integer'image(seq) & " got " & to_hstring(nn_data) &
                        " expected " & to_hstring(packed(seq,mode,model/=0)) severity failure;
                    n:=n+1; transfers<=transfers+1;
                    if n=147 then result_delay:=9; end if;
                end if;
                if result_delay>0 then
                    result_delay:=result_delay-1;
                    if result_delay=0 then
                        rp_class<=std_logic_vector(to_unsigned((3*model+mode) mod 5,3));
                        rp_result_valid<='1'; active:=false;
                    end if;
                end if;
            end if;
        end if;
    end process;
    process
        -- Test sequence: samples before arming, arm, two frames, the result ring.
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
        wait for 40 ns; rst<='0'; dfx_rst<='0'; wait for 80 ns;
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
        assert result_bits(28)='0' report "The window-end commit set the sticky deadline miss" severity failure;
        for i in 0 to 8 loop expected(3*i+2 downto 3*i):=std_logic_vector(to_unsigned(i mod 5,3)); end loop;
        assert result_bits(26 downto 0)=expected severity failure;
        -- The acquisition writer must also win against a publishing result; this sample makes the second window.
        write_sample(PRE_ARM+148);
        wait until result_sequence=u(PRE_ARM+148); wait for 1 ns;
        assert starts=18 and configs=4 and transfers=18*147 severity failure;
        assert result_bits(26 downto 0)=expected and result_bits(29 downto 28)="00" severity failure;
        assert ps_data=u(PRE_ARM+149) and result_contention_seen severity failure;
        wait until mem(RESULT_BASE)=u(2); wait for 1 ns;
        assert mem(RESULT_BASE+2)=x"494D5531" and mem(RESULT_BASE+3)=u(256) severity failure;
        assert mem(RESULT_BASE+4)=u(PRE_ARM+147) and mem(RESULT_BASE+6)=u(PRE_ARM+148) severity failure;
        assert mem(RESULT_BASE+5)(26 downto 0)=expected and mem(RESULT_BASE+7)(26 downto 0)=expected severity failure;
        report "PASS: result ring commits and matching window sequences";
        report "PASS: 18 sequential inferences, 4 reconfigurations, 2646 samples from the windows, normalization, writer contention, PS reads";
        report "PASS: DFX hardware-trigger sequencing and isolation while loading";

        -- A commit beyond the third window's endpoint is late. Reset mid-Direct.
        write_sample(PRE_ARM+149);
        write_sample(PRE_ARM+150);
        assert result_bits(28)='1' report "A newer commit did not set the deadline miss" severity failure;
        wait until starts=22; wait for 1 ns;
        assert transfers=21*147+1 severity failure;
        rst<='1'; first_seq<=1; wait for 40 ns;
        assert cfg_ready='1' and rp_reset_n='0' severity failure;
        rst<='0'; wait until cfg_done='1'; wait for 80 ns;
        for i in 0 to 147 loop write_sample(i); end loop;
        wait until result_bits(27)='1'; wait for 1 ns;
        assert result_sequence=u(147) and result_bits(28)='0' severity failure;
        assert starts=9 and configs=3 and transfers=9*147 severity failure;
        assert result_bits(26 downto 0)=expected severity failure;
        report "PASS: deadline detection and capture reset during a partial network transfer";
        finish;
    end process;
    process
    begin
        -- Timeout of the whole test
        wait for 2 ms;
        assert false report "Test timeout" severity failure;
    end process;
end architecture;

-- Testbench of dfx_control alone: trigger, decouple, reset and completion, and the isolation of ready and result_valid
library ieee;
use ieee.std_logic_1164.all;
use std.env.all;
entity tb_dfx_control is end;
architecture test of tb_dfx_control is
    signal clk : std_logic := '0';
    signal rst, armed, request, decouple : std_logic := '0';
    signal resetn, rp_ready, rp_result_valid : std_logic := '1';
    signal target : std_logic_vector(1 downto 0) := "01";
    signal ready, done, nn_ready, nn_result_valid : std_logic;
    signal triggers : std_logic_vector(2 downto 0);
begin
    clk<=not clk after 4 ns;
    dut: entity work.dfx_control
        port map(clk,rst,armed,request,target,ready,done,
                 triggers,decouple,resetn,rp_ready,rp_result_valid,nn_ready,nn_result_valid);
    process
        procedure tick is
        begin wait until rising_edge(clk); wait for 1 ns; end;
    begin
        rst<='1'; tick; rst<='0'; tick;
        assert ready='0' and triggers="000" and nn_ready='0' and nn_result_valid='0' severity failure;
        armed<='1'; tick;
        assert ready='1' and nn_ready='1' and nn_result_valid='1' severity failure;
        request<='1'; tick; request<='0';
        assert triggers="010" and ready='0' and done='0' and nn_ready='0' and nn_result_valid='0' severity failure;
        for i in 1 to 3 loop tick; assert done='0' and triggers="010" severity failure; end loop;
        decouple<='1'; resetn<='0'; tick;
        assert triggers="000" and ready='0' severity failure;
        decouple<='0'; tick;
        assert done='0' and ready='0' severity failure;
        resetn<='1'; tick;
        assert done='1' and ready='1' and nn_ready='1' severity failure;
        tick; assert done='0' severity failure;
        report "PASS: arm, trigger, decouple, wait for reset, completion pulse, isolation";
        finish;
    end process;
end architecture;
