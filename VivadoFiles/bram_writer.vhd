----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 09/26/2026 02:55:53 PM
-- Design Name: 
-- Module Name: bram_writer - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: 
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

entity bram_writer is
    generic (
        -- BRAM:
        --   8 KiB = 8192 bytes
        --   8192 / 4 = 2048 32-bit words
        --
        -- BRAM word 0 is reserved for write_count.
        -- Each IMU sample is 96 bits = 3 x 32-bit words.
        --
        -- Maximum complete samples:
        --   floor((2048 - 1) / 3) = 682
        --
        -- 512 is used here as the circular-buffer size.
        BUFFER_SAMPLES : positive := 512
    );

    port (
        clk          : in  std_logic;
        rst          : in  std_logic;
        -- Complete IMU sample
        sample_data  : in  std_logic_vector(95 downto 0);
        sample_valid : in  std_logic;
        -- BRAM Port B write interface
        bram_addr    : out std_logic_vector(31 downto 0);
        bram_din     : out std_logic_vector(31 downto 0);
        bram_en      : out std_logic;
        bram_we      : out std_logic_vector(3 downto 0)
    );
end entity bram_writer;


architecture rtl of bram_writer is
    ----------------------------------------------------------------
    -- FSM states
    ----------------------------------------------------------------
    type state_type is (
        INIT,
        IDLE,
        WRITE_0,
        WRITE_1,
        WRITE_2,
        COMMIT
    );

    signal state      : state_type := INIT;
    signal next_state : state_type := INIT;

    ----------------------------------------------------------------
    -- Memory layout constants
    ----------------------------------------------------------------

    -- BRAM byte address 0 is reserved for write_count.
    -- Therefore the first IMU sample starts at byte address 4.
    constant FIRST_SAMPLE_ADDR :
        unsigned(31 downto 0) := to_unsigned(4, 32);

    -- Starting address of the final sample slot.
    constant LAST_SAMPLE_ADDR :
        unsigned(31 downto 0) :=
        to_unsigned(
            4 + ((BUFFER_SAMPLES - 1) * 12),
            32
        );

    ----------------------------------------------------------------
    -- Datapath registers
    ----------------------------------------------------------------

    -- Stores the complete 96-bit sample while its three BRAM
    -- words are being written.
    signal sample_latched :
        std_logic_vector(95 downto 0) := (others => '0');

    -- Number of complete samples that have been committed to BRAM.
    signal write_count :
        unsigned(31 downto 0) := (others => '0');

    -- Starting byte address of the current circular-buffer slot.
    signal write_addr :
        unsigned(31 downto 0) := FIRST_SAMPLE_ADDR;


begin

    ----------------------------------------------------------------
    -- PROCESS 1:
    -- Sequential state and register process
    ----------------------------------------------------------------
    clocked : process(clk, rst)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state          <= INIT;
                sample_latched <= (others => '0');
                write_count    <= (others => '0');
                write_addr     <= FIRST_SAMPLE_ADDR;
            else
                -- Update state to next_state
                state <= next_state;
                
                -- Capture IMU sample if a valid sample is available and the STATE is IDLE
                if state = IDLE and sample_valid = '1' then
                    sample_latched <= sample_data;
                end if;

                ----------------------------------------------------
                -- After the sample has been completely written,
                -- update the producer counter and circular address.
                ----------------------------------------------------
                if state = COMMIT then
                    write_count <= write_count + 1;
                    
                    -- If it is the last addr in the circular buffer we should wrap around
                    if write_addr = LAST_SAMPLE_ADDR then
                        -- Circular-buffer wrap
                        write_addr <= FIRST_SAMPLE_ADDR;
                    else
                        -- Each sample occupies 12 bytes
                        write_addr <= write_addr + 12;
                    end if;
                end if;
            end if;
        end if;
    end process;


    ----------------------------------------------------------------
    -- PROCESS 2:
    -- Combinational next-state logic
    ----------------------------------------------------------------
    nextstate : process(state, sample_valid)
    begin

        -- Default: remain in the current state.
        -- This prevents unintended latches in next_state.
        next_state <= state;

        case state is
            when INIT =>
                next_state <= IDLE;

            when IDLE =>
                if sample_valid = '1' then
                    next_state <= WRITE_0;
                end if;

            when WRITE_0 =>
                next_state <= WRITE_1;

            when WRITE_1 =>
                next_state <= WRITE_2;

            when WRITE_2 =>
                next_state <= COMMIT;

            when COMMIT =>
                next_state <= IDLE;
                
        end case;
    end process;


    ----------------------------------------------------------------
    -- PROCESS 3:
    -- Output logic
    ----------------------------------------------------------------
    output : process(state, sample_latched, write_addr, write_count)
    begin
        -- Default outputs: no BRAM write
        bram_addr <= (others => '0');
        bram_din  <= (others => '0');
        bram_en   <= '0';
        bram_we   <= "0000";

        case state is
            -- Initialize CPU-visible write counter
            when INIT =>
                bram_addr <= x"00000000";
                bram_din  <= x"00000000";
                bram_en <= '1';
                bram_we <= "1111";

            -- No BRAM operation while waiting for a sample
            when IDLE =>
                null;

            -- Sample word 0:
            -- [31:16] = GY
            -- [15:0]  = GX
            when WRITE_0 =>

                bram_addr <= std_logic_vector(write_addr);

                bram_din <=
                    sample_latched(31 downto 16) &
                    sample_latched(15 downto 0);

                bram_en <= '1';
                bram_we <= "1111";


            -- Sample word 1:
            -- [31:16] = AX
            -- [15:0]  = GZ
            when WRITE_1 =>

                bram_addr <=
                    std_logic_vector(write_addr + 4);

                bram_din <=
                    sample_latched(63 downto 48) &
                    sample_latched(47 downto 32);

                bram_en <= '1';
                bram_we <= "1111";


            -- Sample word 2:
            -- [31:16] = AZ
            -- [15:0]  = AY
            when WRITE_2 =>

                bram_addr <=
                    std_logic_vector(write_addr + 8);

                bram_din <=
                    sample_latched(95 downto 80) &
                    sample_latched(79 downto 64);

                bram_en <= '1';
                bram_we <= "1111";


            -- Increment write count
            when COMMIT =>

                bram_addr <= x"00000000";

                bram_din <=
                    std_logic_vector(write_count + 1);

                bram_en <= '1';
                bram_we <= "1111";

        end case;

    end process;

end architecture rtl;