----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/06/2026
-- Design Name: 
-- Module Name: bram_writer - rtl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Writes the 96-bit IMU samples into a circular buffer in the PL BRAM, where the PS reads them.
--              Default layout: sample count at byte 0, the samples from byte 4. With HEADER_BYTES >= 16 it also writes a
--              fault word (byte 4), a format magic (byte 8) and the capacity (byte 12), and the samples start at HEADER_BYTES.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- A sample is complete for the PS only after the count in the header has been written (state COMMIT).
-- After a fault is written the writer stops (HALTED) until reset.
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity bram_writer is
    generic (
        BUFFER_SAMPLES : positive := 512;       -- slots in the circular buffer
        WORDS_PER_SAMPLE : positive := 3;       -- 32-bit words of one sample
        HEADER_BYTES : positive := 4;           -- 4: only the count; 16 or more: count, fault, format magic and capacity
        BASE_ADDR : natural := 0                -- byte address of the buffer in the BRAM
    );
    port (
        clk, rst : in std_logic;

        -- sample
        sample_data : in std_logic_vector(32*WORDS_PER_SAMPLE-1 downto 0);
        sample_valid : in std_logic;                              -- a new sample; it is latched when the writer is idle

        -- BRAM port (through the arbiter)
        bram_addr, bram_din : out std_logic_vector(31 downto 0);
        bram_en : out std_logic;
        bram_we : out std_logic_vector(3 downto 0);

        -- optional
        sample_fault : in std_logic_vector(31 downto 0) := (others => '0');   -- nonzero: the producer reports a fault
        bram_grant : in std_logic := '1'                          -- the arbiter lets the current write through
    );
end entity;

architecture rtl of bram_writer is
    -- Header at reset: INIT clears the count, INIT_FAULT the fault word, INIT_CAPACITY writes the capacity, INIT_FORMAT the
    -- magic. Then every sample goes IDLE -> WRITE_SAMPLE (one word per clock) -> COMMIT (writes the new count).
    type state_type is (INIT, INIT_FAULT, INIT_CAPACITY, INIT_FORMAT,
                        IDLE, WRITE_SAMPLE, COMMIT, WRITE_FAULT, HALTED);
    signal state : state_type := INIT;
    constant SLOT_BYTES : positive := 4*WORDS_PER_SAMPLE;
    constant FIRST_SAMPLE_ADDR : unsigned(31 downto 0) := to_unsigned(BASE_ADDR+HEADER_BYTES,32);
    constant LAST_SAMPLE_ADDR : unsigned(31 downto 0) :=
        to_unsigned(BASE_ADDR+HEADER_BYTES+(BUFFER_SAMPLES-1)*SLOT_BYTES,32);
    signal sample_latched : std_logic_vector(32*WORDS_PER_SAMPLE-1 downto 0);       -- the sample being written
    signal write_count : unsigned(31 downto 0) := (others => '0');                 -- samples completed so far
    signal write_addr : unsigned(31 downto 0) := FIRST_SAMPLE_ADDR;               -- byte address of the current slot
    signal word_index : natural range 0 to WORDS_PER_SAMPLE-1 := 0;               -- word of the sample being written
    signal fault_latched : std_logic_vector(31 downto 0) := (others => '0');       -- first fault seen; 4 = a sample arrived while busy
begin
    assert HEADER_BYTES = 4 or HEADER_BYTES >= 16
        report "Invalid BRAM header size" severity failure;
    assert HEADER_BYTES mod 4 = 0 report "BRAM header must be word aligned" severity failure;

    -- State and counters. A state is left only when the arbiter has granted its write (bram_grant), IDLE needs no grant.
    process(clk,rst)
    begin
        if rst = '1' then
            state <= INIT;
            sample_latched <= (others => '0');
            write_count <= (others => '0');
            write_addr <= FIRST_SAMPLE_ADDR;
            word_index <= 0;
            fault_latched <= (others => '0');
        elsif rising_edge(clk) then
            -- A producer overrun must not silently drop a synchronized tuple: remember the first fault, and report a
            -- sample that arrives while the writer is busy as fault 4.
            if HEADER_BYTES >= 16 and state /= INIT and state /= INIT_FAULT and
               state /= INIT_CAPACITY and state /= INIT_FORMAT and state /= HALTED then
                if sample_fault /= x"00000000" and fault_latched = x"00000000" then
                    fault_latched <= sample_fault;
                elsif sample_valid = '1' and state /= IDLE and fault_latched = x"00000000" then
                    fault_latched <= x"00000004";
                end if;
            end if;
            if bram_grant = '1' or state = IDLE then
                case state is
                    when INIT =>                                -- count word cleared by the output process
                        if HEADER_BYTES >= 16 then state <= INIT_FAULT;
                        else state <= IDLE; end if;
                    when INIT_FAULT => state <= INIT_CAPACITY;
                    when INIT_CAPACITY => state <= INIT_FORMAT;
                    when INIT_FORMAT => state <= IDLE;
                    when IDLE =>                                -- a fault goes first, then the next sample
                        if HEADER_BYTES >= 16 and (fault_latched /= x"00000000" or sample_fault /= x"00000000") then
                            state <= WRITE_FAULT;
                        elsif sample_valid = '1' then
                            sample_latched <= sample_data;
                            write_count <= write_count+1;
                            word_index <= 0;
                            state <= WRITE_SAMPLE;
                        end if;
                    when WRITE_SAMPLE =>
                        if word_index = WORDS_PER_SAMPLE-1 then state <= COMMIT;
                        else word_index <= word_index+1; end if;
                    when COMMIT =>                              -- the sample is complete: next slot, wrap at the end
                        if write_addr = LAST_SAMPLE_ADDR then write_addr <= FIRST_SAMPLE_ADDR;
                        else write_addr <= write_addr+SLOT_BYTES; end if;
                        state <= IDLE;
                    when WRITE_FAULT => state <= HALTED;        -- the fault word is the last write
                    when HALTED => null;
                end case;
            end if;
        end if;
    end process;

    -- BRAM write of the current state (address, data, enables). IDLE and HALTED do not touch the BRAM.
    process(state,sample_latched,write_addr,write_count,word_index,fault_latched)
    begin
        bram_addr <= std_logic_vector(to_unsigned(BASE_ADDR,32));
        bram_din <= (others => '0');
        bram_en <= '1';
        bram_we <= "1111";
        case state is
            when INIT => null;                                              -- byte 0: count 0
            when INIT_FAULT => bram_addr <= std_logic_vector(to_unsigned(BASE_ADDR+4,32));
            when INIT_CAPACITY =>
                bram_addr <= std_logic_vector(to_unsigned(BASE_ADDR+12,32));
                bram_din <= std_logic_vector(to_unsigned(BUFFER_SAMPLES,32));
            when INIT_FORMAT =>
                bram_addr <= std_logic_vector(to_unsigned(BASE_ADDR+8,32));
                bram_din <= x"494D5531";                                    -- format magic IMU1
            when WRITE_SAMPLE =>
                bram_addr <= std_logic_vector(write_addr+4*word_index);
                bram_din <= sample_latched(32*word_index+31 downto 32*word_index);
            when COMMIT => bram_din <= std_logic_vector(write_count);     -- byte 0: the new count
            when WRITE_FAULT =>
                bram_addr <= std_logic_vector(to_unsigned(BASE_ADDR+4,32));
                bram_din <= fault_latched;
            when IDLE | HALTED =>
                bram_en <= '0';
                bram_we <= "0000";
        end case;
    end process;
end architecture rtl;
