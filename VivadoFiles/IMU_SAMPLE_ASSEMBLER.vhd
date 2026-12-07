
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity IMU_SAMPLE_ASSEMBLER is
    Port (
        clk             : in  std_logic;
        rst             : in  std_logic;

        -- Input from SPI controller
        data_in         : in  std_logic_vector(7 downto 0);
        data_valid      : in  std_logic;
        data_ready      : out std_logic;

        -- Output: complete six-axis sample
        imu_sample      : out std_logic_vector(95 downto 0);
        sample_valid    : out std_logic;
        sample_ready    : in  std_logic
    );
end IMU_SAMPLE_ASSEMBLER;

architecture Behavioral of IMU_SAMPLE_ASSEMBLER is

    signal sample_reg : std_logic_vector(95 downto 0)
                        := (others => '0');

    signal high_byte  : std_logic_vector(7 downto 0)
                        := (others => '0');

    signal byte_count : integer range 0 to 11 := 0;

    signal valid_reg  : std_logic := '0';

begin

    imu_sample   <= sample_reg;
    sample_valid <= valid_reg;

    -- Do not accept more bytes while a complete sample
    -- is waiting to be accepted by the next block.
    data_ready <= not valid_reg;

    process(clk)
        variable temp_sample : std_logic_vector(95 downto 0);
        variable channel     : integer range 0 to 5;
    begin
        if rising_edge(clk) then

            if rst = '1' then
                sample_reg <= (others => '0');
                high_byte  <= (others => '0');
                byte_count <= 0;
                valid_reg  <= '0';

            else

                -- Wait until the next block accepts the sample
                if valid_reg = '1' then
                    if sample_ready = '1' then
                        valid_reg <= '0';
                    end if;

                elsif data_valid = '1' then

                    temp_sample := sample_reg;

                    if byte_count mod 2 = 0 then

                        -- First byte: store high byte
                        high_byte <= data_in;

                    else

                        -- Second byte: combine both bytes
                        channel := byte_count / 2;

                        temp_sample(
                            95 - channel*16 downto
                            80 - channel*16
                        ) := high_byte & data_in;

                        sample_reg <= temp_sample;

                    end if;

                    -- Count the received bytes
                    if byte_count = 11 then

                        -- All six channels received
                        byte_count <= 0;
                        valid_reg  <= '1';

                    else
                        byte_count <= byte_count + 1;
                    end if;

                end if;
            end if;
        end if;
    end process;

end Behavioral;
