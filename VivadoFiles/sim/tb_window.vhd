----------------------------------------------------------------------------------
-- Company:
-- Engineer:
--
-- Create Date: 12/09/2026
-- Design Name:
-- Module Name: tb_window - test
-- Project Name:
-- Target Devices:
-- Tool Versions:
-- Description: Testbench of imu_window (Inference/window.vhd). Samples count up; every window must come out as the
--              G_WINDOW_SIZE samples that start G_STRIDE samples after the one before, G_PASSES times in a row.
--
-- Dependencies:
--
-- Revision:
-- Revision 0.01 - File Created
-- Revision 0.02 - Fix the number of windows checked by each test case.
-- Additional Comments:
-- Three configurations (window/stride/passes/buffer): 8/3/2/16, 5/1/1/8 (the defaults of stride and passes) and 6/6/3/6
-- (the buffer is only as large as the window). The output stalls for 300 clocks first, so the buffer fills up and the
-- input has to wait, and then takes only three of every four clocks. The input offers a sample on four of every five
-- clocks. No sample may be lost or repeated.
--
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.env.all;

-- One configuration of imu_window with its driver and checker.
entity window_case is
    generic (WINDOW, STRIDE, PASSES, DEPTH : positive);
    port (clk : in std_logic; done : out boolean := false);
end entity;

architecture test of window_case is
    constant WINDOWS : positive := 40;
    signal rst : std_logic := '1';
    signal data_in, data_out : std_logic_vector(15 downto 0);
    signal valid_in, ready_in, valid_out, ready_out : std_logic;
    signal ticks : natural := 0;
    signal next_sample : natural := 0;  -- the sample at the input
begin
    dut : entity work.imu_window
        generic map (G_NUM_CHANNELS => 1, G_DATA_WIDTH => 16, G_WINDOW_SIZE => WINDOW, G_STRIDE => STRIDE,
                     G_PASSES => PASSES, G_BUFFER_SIZE => DEPTH)
        port map (clk, rst, data_in, valid_in, ready_in, data_out, valid_out, ready_out);

    -- Input: counting samples, four of every five clocks
    data_in <= std_logic_vector(to_unsigned(next_sample, 16));
    valid_in <= '1' when ticks mod 5 /= 4 and rst = '0' else '0';
    -- Output: nothing for 300 clocks, then three of every four clocks
    ready_out <= '1' when ticks > 300 and ticks mod 4 /= 3 else '0';

    process(clk)
        variable w, p, i : natural := 0;  -- the sample that comes out next: window, pass, position
    begin
        if rising_edge(clk) then
            ticks <= ticks+1;
            if ticks = 3 then rst <= '0'; end if;
            if rst = '0' then
                if valid_in = '1' and ready_in = '1' then next_sample <= next_sample+1; end if;
                if valid_out = '1' and ready_out = '1' then
                    assert to_integer(unsigned(data_out)) = w*STRIDE+i
                        report "Window " & integer'image(w) & " pass " & integer'image(p) & " position " &
                               integer'image(i) & ": got " & integer'image(to_integer(unsigned(data_out))) &
                               ", expected " & integer'image(w*STRIDE+i) severity failure;
                    if i = WINDOW-1 then
                        i := 0;
                        if p = PASSES-1 then p := 0; w := w+1; else p := p+1; end if;
                        if w = WINDOWS then done <= true; end if;
                    else
                        i := i+1;
                    end if;
                end if;
            end if;
        end if;
    end process;
end architecture;

library ieee;
use ieee.std_logic_1164.all;
use std.env.all;

entity tb_window is end;
architecture test of tb_window is
    signal clk : std_logic := '0';
    signal done : boolean_vector(0 to 2);
begin
    clk <= not clk after 4 ns;
    case_a : entity work.window_case generic map (8, 3, 2, 16) port map (clk, done(0));
    case_b : entity work.window_case generic map (5, 1, 1, 8) port map (clk, done(1));
    case_c : entity work.window_case generic map (6, 6, 3, 6) port map (clk, done(2));
    process
    begin
        wait until done = (true, true, true) for 1 ms;
        assert done = (true, true, true) report "Test timeout" severity failure;
        report "PASS: imu_window stride, passes, full buffer and output stalls: 40 windows in each of 3 configurations";
        finish;
    end process;
end architecture;
