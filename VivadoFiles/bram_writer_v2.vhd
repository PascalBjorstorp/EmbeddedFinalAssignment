library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity bram_writer_v2 is
    generic (
        BUFFER_SAMPLES : positive := 512;
        CLOCK_HZ       : positive := 125_000_000
    );
    port (
        clk             : in  std_logic;
        rst             : in  std_logic;
        sample_data     : in  std_logic_vector(95 downto 0);
        sample_valid    : in  std_logic;
        sample_index    : in  std_logic_vector(31 downto 0);
        sample_odr_hz   : in  std_logic_vector(15 downto 0);
        sample_mode     : in  std_logic_vector(1 downto 0);
        sample_preset   : in  std_logic_vector(2 downto 0);
        bram_addr       : out std_logic_vector(31 downto 0);
        bram_din        : out std_logic_vector(31 downto 0);
        bram_en         : out std_logic;
        bram_we         : out std_logic_vector(3 downto 0)
    );
end entity;

architecture rtl of bram_writer_v2 is
    -- Header words: committed count, slot count, words per slot, format magic.
    -- A slot contains three axis words, sample ID, settings, and timestamp_us.
    -- A reader can retain one slot of headroom to avoid an in-progress overwrite.
    constant WORDS_PER_SAMPLE : positive := 6;
    constant BYTES_PER_SAMPLE : positive := 4 * WORDS_PER_SAMPLE;
    constant FIRST_ADDRESS    : natural := 16;
    constant LAST_ADDRESS     : natural := FIRST_ADDRESS + (BUFFER_SAMPLES - 1) * BYTES_PER_SAMPLE;
    constant CYCLES_PER_US    : positive := CLOCK_HZ / 1_000_000;

    type state_type is (RESET_HEADER, HEADER, IDLE, WRITE_SAMPLE, COMMIT);
    type word_array is array (0 to WORDS_PER_SAMPLE - 1) of std_logic_vector(31 downto 0);

    signal state : state_type := RESET_HEADER;
    signal words : word_array;
    signal header_index : natural range 1 to 3 := 1;
    signal word_index   : natural range 0 to WORDS_PER_SAMPLE - 1 := 0;
    signal slot_address : natural range FIRST_ADDRESS to LAST_ADDRESS := FIRST_ADDRESS;
    signal commit_count : unsigned(31 downto 0) := (others => '0');
    signal previous_valid : std_logic := '0';
    signal tick_count : natural range 0 to CYCLES_PER_US - 1 := 0;
    signal timestamp_us : unsigned(31 downto 0) := (others => '0');
begin
    assert CLOCK_HZ mod 1_000_000 = 0 report "CLOCK_HZ must be an integer number of MHz" severity failure;

    process (clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state <= RESET_HEADER;
                previous_valid <= '0';
                header_index <= 1;
                word_index <= 0;
                slot_address <= FIRST_ADDRESS;
                commit_count <= (others => '0');
                tick_count <= 0;
                timestamp_us <= (others => '0');
            else
                previous_valid <= sample_valid;
                if tick_count = CYCLES_PER_US - 1 then
                    tick_count <= 0;
                    timestamp_us <= timestamp_us + 1;
                else
                    tick_count <= tick_count + 1;
                end if;

                case state is
                    when RESET_HEADER =>
                        state <= HEADER;
                    when HEADER =>
                        if header_index = 3 then
                            state <= IDLE;
                        else
                            header_index <= header_index + 1;
                        end if;
                    when IDLE =>
                        if sample_valid = '1' and previous_valid = '0' then
                            words(0) <= sample_data(31 downto 0);   -- GY | GX
                            words(1) <= sample_data(63 downto 32);  -- AX | GZ
                            words(2) <= sample_data(95 downto 64);  -- AZ | AY
                            words(3) <= sample_index;
                            words(4) <= "00000000000" & sample_preset & sample_mode & sample_odr_hz;
                            words(5) <= std_logic_vector(timestamp_us);
                            word_index <= 0;
                            state <= WRITE_SAMPLE;
                        end if;
                    when WRITE_SAMPLE =>
                        if word_index = WORDS_PER_SAMPLE - 1 then
                            state <= COMMIT;
                        else
                            word_index <= word_index + 1;
                        end if;
                    when COMMIT =>
                        commit_count <= commit_count + 1;
                        if slot_address = LAST_ADDRESS then
                            slot_address <= FIRST_ADDRESS;
                        else
                            slot_address <= slot_address + BYTES_PER_SAMPLE;
                        end if;
                        state <= IDLE;
                end case;
            end if;
        end if;
    end process;

    process (state, rst, header_index, word_index, slot_address, words, commit_count)
    begin
        bram_addr <= (others => '0');
        bram_din <= (others => '0');
        bram_en <= '0';
        bram_we <= "0000";

        if rst = '0' and state /= IDLE then
            bram_en <= '1';
            bram_we <= "1111";
            case state is
                when RESET_HEADER => null; -- Reset the committed count at byte address 0.
                when HEADER =>
                    bram_addr <= std_logic_vector(to_unsigned(4 * header_index, 32));
                    case header_index is
                        when 1 => bram_din <= std_logic_vector(to_unsigned(BUFFER_SAMPLES, 32));
                        when 2 => bram_din <= std_logic_vector(to_unsigned(WORDS_PER_SAMPLE, 32));
                        when 3 => bram_din <= x"494D5532"; -- Format magic IMU2, published last.
                    end case;
                when WRITE_SAMPLE =>
                    bram_addr <= std_logic_vector(to_unsigned(slot_address + 4 * word_index, 32));
                    bram_din <= words(word_index);
                when COMMIT =>
                    bram_din <= std_logic_vector(commit_count + 1);
                when IDLE => null;
            end case;
        end if;
    end process;
end architecture;
