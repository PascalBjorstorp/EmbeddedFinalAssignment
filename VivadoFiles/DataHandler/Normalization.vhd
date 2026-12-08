----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: normalizer - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Normalizes one six-axis sample: Q6 input, Q12 output. Per channel out = (in - mean) * gain, rounded and
--              saturated to 16 bit. The six channels share one DSP48E1 and take 9 clocks.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- Word layout (input and output): 16 bit per channel, gx in the low bits, then gy, gz, ax, ay, az.
-- Pipeline: subtract mean (Q6) -> multiply by gain (Q20, gives Q26) -> round to Q12 -> saturate.
-- An activate pulse while a sample is being processed is ignored, so activate at most once per 9 clocks.
-- The means and gains are generics, set from the recorded training data (see README). The PC tools read them from
-- this file (PCFiles/dataset/imu_hardware_settings.py): keep them in the form 'name : integer := value'.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity normalizer is
    generic (
        -- Q6 means from the recorded, decimated FIR stream. The Q20 gains
        -- keep the measured FIR and IIR peaks within +/-6 in Q12 output units.
        MU_AX : integer := -2; MU_AY : integer := -12; MU_AZ : integer := 0;     -- accelerometer means (Q6)
        MU_GX : integer := 6; MU_GY : integer := 15; MU_GZ : integer := 3;       -- gyroscope means (Q6)
        K_AX : positive := 277691; K_AY : positive := 583555; K_AZ : positive := 298925;  -- accelerometer gains (Q20)
        K_GX : positive := 24474; K_GY : positive := 25947; K_GZ : positive := 21793      -- gyroscope gains (Q20)
    );
    port (
        -- clock and reset
        clk        : in  std_logic;
        rst        : in  std_logic;                               -- synchronous, active high

        -- input
        data_in    : in  std_logic_vector(95 downto 0);           -- six Q6 channels
        activate   : in  std_logic;                               -- data_in is valid: start a sample

        -- output
        data_out   : out std_logic_vector(95 downto 0);           -- six Q12 channels
        data_ready : out std_logic                                -- one clock pulse: data_out is a new sample
    );
end normalizer;

architecture Behavioral of normalizer is
    type offset_rom is array (0 to 5) of signed(16 downto 0);
    type gain_rom is array (0 to 5) of signed(24 downto 0);
    -- Per channel constants in the order of the data word: gx, gy, gz, ax, ay, az.
    constant MU : offset_rom := (to_signed(MU_GX,17), to_signed(MU_GY,17), to_signed(MU_GZ,17),
                                 to_signed(MU_AX,17), to_signed(MU_AY,17), to_signed(MU_AZ,17));
    constant K : gain_rom := (to_signed(K_GX,25), to_signed(K_GY,25), to_signed(K_GZ,25),
                             to_signed(K_AX,25), to_signed(K_AY,25), to_signed(K_AZ,25));

    -- cycle 0..8 is one sample, IDLE (9) waits for the next one.
    constant IDLE : natural := 9;
    signal cycle : natural range 0 to IDLE := IDLE;
    signal input_shift : std_logic_vector(95 downto 0);             -- channels still to do, the next one in the low bits
    signal output_shift : std_logic_vector(79 downto 0);                  -- results of the first five channels

    -- Datapath registers: subtract -> multiply -> round -> saturate.
    signal difference : signed(16 downto 0);                        -- input - mean, Q6
    signal gain : signed(24 downto 0);                              -- gain of the channel, Q20
    signal product : signed(41 downto 0);                           -- difference * gain, Q26 (in the DSP48E1)
    signal rounded : signed(28 downto 0);                           -- product rounded to Q12
    signal normalized : std_logic_vector(15 downto 0);              -- rounded and saturated to 16 bit
    attribute use_dsp : string;
    attribute use_dsp of product : signal is "yes";
    attribute use_dsp of rounded : signal is "no";
begin
    -- Saturate to the signed 16 bit range.
    normalized <= x"7FFF" when rounded > 32767 else
                  x"8000" when rounded < -32768 else
                  std_logic_vector(rounded(15 downto 0));

    -- One sample takes 9 clocks: six for the channels (cycle 0..5), then three to drain the pipeline.
    -- Every stage works on the channel the stage before it had one clock earlier:
    --   cycle 0..5  load      difference <= channel - mean, gain <= gain of the channel
    --   cycle 1..6  multiply  product <= difference * gain
    --   cycle 2..7  round     rounded <= product in Q12
    --   cycle 3..8  collect   the saturated result goes into output_shift (cycle 8: the sixth result completes the word)
    clocked : process(clk)
    begin
        if rising_edge(clk) then
            data_ready <= '0';
            if rst = '1' then
                cycle <= IDLE;
                data_out <= (others => '0');
            elsif cycle = IDLE then                                 -- wait for a sample and take it
                if activate = '1' then
                    input_shift <= data_in;
                    cycle <= 0;
                end if;
            else
                cycle <= cycle+1;

                if cycle <= 5 then                                  -- load: next channel is in the low 16 bits
                    difference <= resize(signed(input_shift(15 downto 0)),17)-MU(cycle);
                    gain <= K(cycle);
                    input_shift <= x"0000" & input_shift(95 downto 16);
                end if;

                if cycle >= 1 and cycle <= 6 then                   -- multiply (DSP48E1)
                    product <= difference * gain;
                end if;

                if cycle >= 2 and cycle <= 7 then                   -- round
                    -- Q26 -> Q12; nearest, ties away from zero.
                    if product(13) = '1' and (product(41) = '0' or product(12 downto 0) /= "0000000000000") then
                        rounded <= resize(product(41 downto 14),29)+1;
                    else
                        rounded <= resize(product(41 downto 14),29);
                    end if;
                end if;

                if cycle = 8 then                                   -- last channel: publish the whole word
                    data_out <= normalized & output_shift;
                    data_ready <= '1';
                elsif cycle >= 3 then                               -- first channel ends up in the low bits
                    output_shift <= normalized & output_shift(79 downto 16);
                end if;
            end if;
        end if;
    end process clocked;
end Behavioral;
