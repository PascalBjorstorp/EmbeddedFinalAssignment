----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 11/17/2020 01:33:28 PM
-- Design Name: 
-- Module Name: CTRL - fsm_ctrl
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: SPI master for the IMU (LSM6DSO32). After reset it writes the configuration registers, reads them back to
--              verify the sensor, and then reads the one register that addr1 asks for, one byte per transaction.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- clk is the SPI clock reference (from clock_div). SCLK is the inverted clk while bits are shifted, low otherwise.
-- Write (s_conf_1..3): a 16 bit word, address then value, then chip select high for 15 clocks.
-- Read (s1..s6): chip select low, the address with bit 7 set (read), 8 clocks of pause, then the 8 data bits.
-- Configuration words: enable BDU and automatic address increment, accelerometer 833 Hz, gyroscope 833 Hz.
-- Verification: WHO_AM_I (expected 0x6C) and the three configuration registers are read back first. data_ready
-- is only given when this has passed. A wrong byte stops the block in s_error with data1 = 0xFF (all LEDs on)
-- until reset. A high en in the idle state (s0) starts the configuration and verification again.
-- 
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
USE ieee.std_logic_arith.all;

entity CTRL is
    Port ( -- clock and reset
           clk : in STD_LOGIC;                                    -- SPI clock reference
           rst : in STD_LOGIC;                                    -- asynchronous, active high

           -- from addrSM
           en : in STD_LOGIC;                                     -- configure the sensor again
           addr1 : in STD_LOGIC_VECTOR (7 downto 0);              -- register to read (bit 7 is ignored)

           -- to addrSM
           data1 : out STD_LOGIC_VECTOR (7 downto 0);             -- the byte that was read
           data_ready : out STD_LOGIC;                            -- data1 is a new byte (only after the verification)

           -- SPI bus
           cs : out STD_LOGIC;                                    -- chip select, active low
           SCLK : out STD_LOGIC;
           MOSI : out STD_LOGIC;
           MISO : in STD_LOGIC);
end CTRL;

architecture fsm_ctrl of CTRL is

   -- Architecture Declarations
   signal addr_reg, data_reg :std_logic_vector(7 downto 0);  -- address being sent / byte being received
   signal addr_reg_conf : std_logic_vector(15 downto 0);     -- configuration word being sent
   signal count :unsigned(2 downto 0);                       -- bit counter of a read
   signal count_conf :unsigned(3 downto 0);                  -- bit counter of a configuration write and the pause after it

   -- Configure accel and gyro
   -- Configuration words: register address and value
   type conf_rom_type is array (0 to 2) of std_logic_vector(15 downto 0);
    constant conf_rom : conf_rom_type := (
        x"1244", -- Enable BDU and automatic address increment
        x"1070", -- Accelerometer: 833 Hz
        x"1170"  -- Gyroscope: 833 Hz
    );

    signal conf_index : integer range conf_rom'low
                                  to conf_rom'high := 0;
   -- signal count_long :unsigned(27 downto 0);

   signal conf_flag: std_logic:='0';                         -- all configuration words are written
   -- Read back WHO_AM_I and the three configuration registers before acquisition.
   type verify_rom_type is array (0 to 3) of std_logic_vector(15 downto 0);
   constant verify_rom : verify_rom_type := (x"0F6C", x"1244", x"1070", x"1170"); -- register address and expected value
   signal verify_index : integer range 0 to 3 := 0;          -- register being verified
   signal verified : std_logic := '0';                       -- the configuration is read back correctly
   TYPE STATE_TYPE IS (
      s0,                                                    -- idle: choose between configuration and a read
      s1,                                                    -- chip select low, load the address
      s2,                                                    -- send the 8 address bits
      s3,                                                    -- 8 clocks of pause
      s4,                                                    -- receive the 8 data bits
      s5,                                                    -- the byte is here
      s6,                                                    -- the read is done
      s_conf_1,                                              -- load the configuration word
      s_conf_2,                                              -- send the 16 bits of the word
      s_conf_3, --delay 15
      s_error                                                -- verification failed
   );

   -- State vector declaration
   ATTRIBUTE state_vector : string;
   ATTRIBUTE state_vector OF fsm_ctrl : ARCHITECTURE IS "current_state" ;


   -- Declare current and next state signals
   SIGNAL current_state : STATE_TYPE ;
   SIGNAL next_state : STATE_TYPE ;


begin

   ----------------------------------------------------------------------------
   -- State, bit counters, the address and the byte being received. Asynchronous reset.
   clocked : PROCESS(
      clk,
      rst
   )
   ----------------------------------------------------------------------------
   BEGIN
      IF (rst = '1') THEN
        current_state <= s0;

        count <= (others=>'0');
        count_conf <= (others=>'0');
        addr_reg <= (others=>'0');
        data_reg <= (others=>'0');

        conf_index <= conf_rom'low;
        conf_flag <= '0';
        verified <= '0';
        verify_index <= 0;


      ELSIF (clk'EVENT AND clk = '1') THEN
         current_state <= next_state;
         -- Default Assignment To Internals

         -- Combined Actions for internal signals only
         CASE current_state IS
         WHEN s0 =>                                          -- idle: clear the counters, a high en restarts the configuration
            count <= (others=>'0');
            count_conf <= (others=>'0');
             addr_reg<= (others=>'1');
             addr_reg_conf<= (others=>'0');
             data_reg<= (others=>'0');
             if en = '1' then
                conf_index <= conf_rom'low;
                conf_flag <= '0';
                verified <= '0';
                verify_index <= 0;
            end if;
         WHEN s1 =>                                          -- the register to verify, then the one asked for in addr1, with the read bit
            if verified = '0' then
                addr_reg <= '1' & verify_rom(verify_index)(14 downto 8);
            else
                addr_reg <= '1' & addr1(6 downto 0);
            end if;
         --addr_reg <= '1' & "0110100";
         WHEN s2 =>                                          -- shift the address out
            addr_reg <= addr_reg(6 downto 0) & '0';
            count <= count +1;
         WHEN s3 =>                                          -- pause
             count <= count +1;
         WHEN s4 =>                                          -- shift the byte in
            data_reg <= data_reg(6 downto 0) & MISO ;
            count <= count +1;

         WHEN s5 =>                                          -- while verifying: a correct byte moves on to the next register
            if verified = '0' and data_reg = verify_rom(verify_index)(7 downto 0) then
                if verify_index = verify_rom'high then
                    verified <= '1';
                else
                    verify_index <= verify_index + 1;
                end if;
            end if;
         WHEN s_conf_1 =>                                    -- load the next configuration word
            addr_reg_conf <= conf_rom(conf_index);
            count_conf <= (others => '0');
         WHEN s_conf_2 =>                                    -- shift the word out
            addr_reg_conf <= addr_reg_conf(14 downto 0) & '0';
            count_conf <= count_conf +1;
         WHEN s_conf_3 =>                                    -- pause, then the next word; after the last one the configuration is done
            count_conf <= count_conf + 1;

            if count_conf = 14 then
                if conf_index < conf_rom'high then
                    conf_index <= conf_index + 1;
                else
                    conf_flag <= '1';
                end if;
            end if;

         WHEN OTHERS =>
            NULL;
         END CASE;

      END IF;

   END PROCESS clocked;


   ----------------------------------------------------------------------------
   -- Next state. Configuration: s0 -> s_conf_1..3 (per word) -> s0. Read: s0 -> s1 -> s2 -> s3 -> s4 -> s5 -> s6 -> s0.
   nextstate : PROCESS (
        current_state,
        en,
        count,
        count_conf,
        conf_flag,
        conf_index, verified, verify_index, data_reg
    )
   ----------------------------------------------------------------------------
   BEGIN
      CASE current_state IS
      WHEN s0 =>                                             -- configure first, or when en is high; else read
         IF (conf_flag='0' or en='1') THEN
            next_state <= s_conf_1;
         ELSE
            next_state <= s1;
         END IF;
      WHEN s1 =>
            next_state <= s2;
      WHEN s2 =>
         IF (count = 7) THEN
            next_state <= s3;
         ELSE
            next_state <= s2;
         END IF;
      WHEN s3 =>
         IF (count = 7) THEN
            next_state <= s4;
         ELSE
            next_state <= s3;
         END IF;
      WHEN s4 =>
         IF (count = 7) THEN
            next_state <= s5;
         ELSE
            next_state <= s4;
         END IF;

      WHEN s5 =>                                             -- a wrong byte while verifying is an error
            if verified = '0' and data_reg /= verify_rom(verify_index)(7 downto 0) then
                next_state <= s_error;
            else
                next_state <= s6;
            end if;
      WHEN s_error =>                                        -- stay until reset
            next_state <= s_error; -- Reset BTN0 to retry a failed configuration.
      WHEN s6 =>                                             -- one byte done
            --       IF (next_reg = '1' ) THEN
            next_state <= s0;
      --       ELSE
      --       next_state <= s6;
      --      END IF;
      --configuration phase

      WHEN s_conf_1 =>                                       -- configuration phase
            next_state <= s_conf_2;

      WHEN s_conf_2 =>                                       -- 16 bits
         IF (count_conf = 15) THEN
            next_state <= s_conf_3;
         ELSE
            next_state <= s_conf_2;
         END IF;

      WHEN s_conf_3 =>                                       -- 15 clocks pause
         IF (count_conf = 14) THEN
             IF (conf_index < conf_rom'high) THEN
                 next_state <= s_conf_1;
            ELSE
                 next_state <= s0;
             END IF;
         ELSE
             next_state <= s_conf_3;
         END IF;

      WHEN OTHERS =>
         next_state <= s0;
      END CASE;

   END PROCESS nextstate;


   ----------------------------------------------------------------------------
   -- Outputs of the SPI bus. cs, MOSI and the byte keep their value in states that do not set them.
   output : PROCESS (
        current_state, clk, addr_reg, addr_reg_conf, data_reg, verified
    )
   ----------------------------------------------------------------------------
   BEGIN
      -- Default Assignment
      --cs<= '1';
      -- Default Assignment To Internals

      -- Combined Actions
      CASE current_state IS
      WHEN s0 =>                                             -- idle: chip select high, SCLK low
         cs<= '1';
         MOSI<='0';
         data1 <= (others=>'0');
         SCLK<='0';
         data_ready <='0';
      WHEN s1 =>                                             -- chip select low
         cs<= '0';
         SCLK <= '0';
      WHEN s2 =>                                             -- address bit on MOSI, SCLK is the inverted clock
         MOSI<= addr_reg(7);
         SCLK <= not clk;
         cs<= '0';
      WHEN s3 =>                                             -- SCLK low
         SCLK <= '0';
         cs<= '0';
      WHEN s4 =>                                             -- SCLK clocks the data in
         SCLK<= not clk;
         cs<= '0';
      WHEN s5 =>                                             -- the byte is output, data_ready only when verified
         SCLK <= '0';
         data1<=data_reg;
         data_ready <= verified;
       WHEN s6 =>                                            -- data_ready low again
         SCLK<='0';
         data1<=data_reg;
         data_ready <='0';

       WHEN s_conf_1 =>                                      -- chip select low
         cs<= '0';
         SCLK <= '0';

       WHEN s_conf_2 =>                                      -- configuration bit on MOSI, SCLK is the inverted clock
         MOSI<= addr_reg_conf(15);
         SCLK <= not clk;
         cs<= '0';
       WHEN s_conf_3 =>                                      -- chip select high for the pause
         SCLK<='0';
         cs <= '1';


      WHEN s_error =>                                        -- bus idle, all LEDs on
         cs <= '1';
         SCLK <= '0';
         MOSI <= '0';
         data1 <= x"FF"; -- All connected LEDs on: configuration readback failed.
         data_ready <= '0';
      WHEN OTHERS =>
         NULL;
      END CASE;

   END PROCESS output;

-- Concurrent Statements

end fsm_ctrl;
