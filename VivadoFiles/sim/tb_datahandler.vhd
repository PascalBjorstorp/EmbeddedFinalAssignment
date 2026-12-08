----------------------------------------------------------------------------------
-- Company:
-- Engineer:
--
-- Create Date: 12/07/2026
-- Design Name:
-- Module Name: tb_datahandler - Behavioral
-- Project Name:
-- Target Devices:
-- Tool Versions:
-- Description: Replay recorded IMU samples through the DataHandler BD.
--
-- Dependencies:
--
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
--
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use ieee.std_logic_textio.all;
use std.textio.all;
use std.env.all;

entity tb_datahandler is
    generic (
        VECTOR_FILE : string := "pipeline_vectors.txt"
    );
end tb_datahandler;

architecture Behavioral of tb_datahandler is
    component DataHandler_inst_0 is
        port (
            fetch_clk, clk, rst : in std_logic;
            data_in : in std_logic_vector(95 downto 0);
            activate : in std_logic;
            sel : in std_logic_vector(1 downto 0);
            data_out : out std_logic_vector(95 downto 0);
            data_ready : out std_logic;
            nn_data : out std_logic_vector(95 downto 0);
            nn_valid : out std_logic
        );
    end component;
    component bramHandling_inst_0 is
        port (
            BRAM_PORTA_addr : in std_logic_vector(12 downto 0);
            BRAM_PORTA_clk : in std_logic;
            BRAM_PORTA_din : in std_logic_vector(31 downto 0);
            BRAM_PORTA_dout : out std_logic_vector(31 downto 0);
            BRAM_PORTA_en, BRAM_PORTA_rst : in std_logic;
            BRAM_PORTA_we : in std_logic_vector(3 downto 0);
            clk, rst : in std_logic;
            sample_data : in std_logic_vector(95 downto 0);
            sample_valid : in std_logic
        );
    end component;
    signal clk, fetch_clk, activate, ps_clk : std_logic := '0';
    signal bram_en : std_logic := '0';
    signal bram_addr : std_logic_vector(12 downto 0) := (others => '0');
    signal bram_word : std_logic_vector(31 downto 0);
    signal rst : std_logic := '1';
    signal raw : std_logic_vector(95 downto 0) := (others => '0');
    signal sel_fir : std_logic_vector(1 downto 0) := "00";
    signal fir, iir, fir_nn, iir_nn : std_logic_vector(95 downto 0);
    signal fir_valid, iir_valid, fir_nn_valid, iir_nn_valid : std_logic;
begin
    clk <= not clk after 4 ns;
    ps_clk <= not ps_clk after 10 ns;
    fetch_clk <= not fetch_clk after 96 ns when rst = '0' else '0';

    fir_path : DataHandler_inst_0
        port map(fetch_clk, clk, rst, raw, activate, sel_fir,
                 fir, fir_valid, fir_nn, fir_nn_valid);
    iir_path : DataHandler_inst_0
        port map(fetch_clk, clk, rst, raw, activate, "10",
                 iir, iir_valid, iir_nn, iir_nn_valid);

    recorder : bramHandling_inst_0
        port map(BRAM_PORTA_addr => bram_addr, BRAM_PORTA_clk => ps_clk,
                 BRAM_PORTA_din => (others => '0'), BRAM_PORTA_dout => bram_word,
                 BRAM_PORTA_en => bram_en, BRAM_PORTA_rst => rst, BRAM_PORTA_we => "0000",
                 clk => clk, rst => rst, sample_data => fir, sample_valid => fir_valid);

    process
        file vectors : text open read_mode is VECTOR_FILE;
        variable l : line;
        variable x, expected_fir, expected_iir, expected_fir_nn, expected_iir_nn :
            std_logic_vector(95 downto 0);
        variable valid, retain : integer;
        variable n, filtered, decimated, raw_count : natural := 0;
        variable f_count, i_count, fn_count, in_count : natural;
        variable cycles, addr : natural;
        variable recorded : std_logic_vector(95 downto 0);
        procedure check_word(address : natural; expected : std_logic_vector(31 downto 0)) is
        begin
            wait until falling_edge(ps_clk);
            bram_addr <= std_logic_vector(to_unsigned(address, bram_addr'length));
            bram_en <= '1';
            wait until rising_edge(ps_clk);
            wait until rising_edge(ps_clk);
            wait for 1 ns;
            assert bram_word = expected
                report "BRAM readback mismatch at byte address " & integer'image(address) &
                    ", sample " & integer'image(n) severity failure;
            bram_en <= '0';
        end procedure;
    begin
        wait for 2 us;
        rst <= '0';
        wait for 20 us;
        while not endfile(vectors) loop
            readline(vectors,l);
            hread(l,x);
            read(l,valid);
            read(l,retain);
            hread(l,expected_fir);
            hread(l,expected_iir);
            hread(l,expected_fir_nn);
            hread(l,expected_iir_nn);

            if valid = 1 then
                -- The last startup input performs extra gravity normalization.
                -- Give it time to finish before the first filtered sample.
                if filtered = 0 then
                    wait for 6 us;
                end if;
                sel_fir <= "01";
                cycles := 24000; -- 192 us, exceeds the FIR initiation interval.
            else
                sel_fir <= "00"; -- Raw bypass while compensation initializes.
                cycles := 288;
            end if;

            wait until falling_edge(fetch_clk);
            raw <= x;
            activate <= '1', '0' after 192 ns;
            wait until rising_edge(fetch_clk);

            f_count := 0; i_count := 0; fn_count := 0; in_count := 0;
            for k in 1 to cycles loop
                wait until rising_edge(clk);
                if fir_valid = '1' then
                    f_count := f_count + 1;
                    if valid = 0 then
                        assert fir = x report "Raw bypass mismatch at sample " & integer'image(n) severity failure;
                    else
                        assert fir = expected_fir report "FIR mismatch at sample " & integer'image(n) severity failure;
                    end if;
                end if;
                if iir_valid = '1' then
                    i_count := i_count + 1;
                    assert valid = 1 and iir = expected_iir
                        report "IIR mismatch at sample " & integer'image(n) severity failure;
                end if;
                if fir_nn_valid = '1' then
                    fn_count := fn_count + 1;
                    assert retain = 1 and fir_nn = expected_fir_nn
                        report "FIR NN mismatch at sample " & integer'image(n) severity failure;
                end if;
                if iir_nn_valid = '1' then
                    in_count := in_count + 1;
                    assert retain = 1 and iir_nn = expected_iir_nn
                        report "IIR NN mismatch at sample " & integer'image(n) severity failure;
                end if;
            end loop;

            assert f_count = 1 and i_count = valid
                report "Missing or duplicate recorder sample " & integer'image(n) &
                    " (FIR=" & integer'image(f_count) & ", IIR=" & integer'image(i_count) & ")" severity failure;
            assert fn_count = retain and in_count = retain
                report "Missing or duplicate NN sample " & integer'image(n) severity failure;
            if valid = 0 then recorded := x; else recorded := expected_fir; end if;
            addr := 4 + 12 * (n mod 512);
            check_word(0, std_logic_vector(to_unsigned(n+1,32)));
            for word in 0 to 2 loop
                check_word(addr + 4*word, recorded(32*word+31 downto 32*word));
            end loop;

            n := n + 1;
            filtered := filtered + valid;
            decimated := decimated + retain;
            raw_count := raw_count + 1 - valid;
            if n mod 256 = 0 or (valid = 1 and (filtered = 1 or filtered mod 16 = 0)) then
                report "Replayed " & integer'image(n) & " samples";
            end if;
        end loop;
        report "PASS: " & integer'image(n) & " input samples; " &
            integer'image(raw_count) & " raw bypass; " & integer'image(filtered) &
            " samples per filter; " & integer'image(decimated) & " NN samples per filter; all BRAM readbacks matched";
        finish;
        wait;
    end process;
end Behavioral;
