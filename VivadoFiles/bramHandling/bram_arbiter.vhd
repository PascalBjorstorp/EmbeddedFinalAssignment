----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/08/2026
-- Design Name: 
-- Module Name: bram_arbiter - rtl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Shares the PL BRAM port between the sample writer, the network result writer and the reader.
--              Priority: writer, then result writer, then reader. A granted read returns its data on the next clock.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- The PS has its own port A, so it does not go through this arbiter.
-- A write never waits; only the reader and the result writer are held off (read_grant, result_grant).
-- 
----------------------------------------------------------------------------------

library ieee;
use ieee.std_logic_1164.all;

entity bram_arbiter is
    port (
        -- sample writer (bram_writer): highest priority
        writer_addr, writer_data : in std_logic_vector(31 downto 0);
        writer_en : in std_logic;
        writer_we : in std_logic_vector(3 downto 0);

        -- reader
        read_addr : in std_logic_vector(31 downto 0);
        read_request : in std_logic;
        read_grant : out std_logic;                          -- the read goes through; the data is on the BRAM output one clock later

        -- what the writer has just written
        commit_valid : out std_logic;                        -- the writer wrote the sample count (byte 0): one more sample is complete
        commit_count : out std_logic_vector(31 downto 0);    -- that count
        capture_fault : out std_logic;                       -- the writer wrote a nonzero fault word (byte 4)

        -- the BRAM port
        bram_addr, bram_din : out std_logic_vector(31 downto 0);
        bram_en : out std_logic;
        bram_we : out std_logic_vector(3 downto 0);

        -- network result writer: second priority, unused inputs stay idle
        result_addr, result_data : in std_logic_vector(31 downto 0) := (others => '0');
        result_en : in std_logic := '0';
        result_we : in std_logic_vector(3 downto 0) := "0000";
        result_grant : out std_logic := '0'                  -- the result write goes through (it waits while the writer writes)
    );
end entity;

architecture rtl of bram_arbiter is
begin
    -- Grants: the writer always wins, the result writer wins over the reader.
    read_grant <= read_request and not writer_en and not result_en;
    result_grant <= not writer_en;
    -- The BRAM sees the winner's address, data and write enables; a read has no write enables.
    bram_addr <= writer_addr when writer_en='1' else result_addr when result_en='1' else read_addr;
    bram_din <= writer_data when writer_en='1' else result_data;
    bram_en <= writer_en or result_en or read_request;
    bram_we <= writer_we when writer_en='1' else result_we when result_en='1' else "0000";
    -- The writer's header words: byte 0 holds the sample count, byte 4 the fault word.
    commit_valid <= '1' when writer_en='1' and writer_we="1111" and writer_addr=x"00000000" else '0';
    commit_count <= writer_data;
    capture_fault <= '1' when writer_en='1' and writer_we="1111" and writer_addr=x"00000004" and writer_data/=x"00000000" else '0';
end architecture;
