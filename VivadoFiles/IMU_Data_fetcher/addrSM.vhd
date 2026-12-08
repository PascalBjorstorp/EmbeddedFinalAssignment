----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 12/04/2026
-- Design Name: 
-- Module Name: addrSM - fsm
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: Sequences the register reads of one IMU sample over the SPI controller (CTRL): it polls the status register,
--              and when both the accelerometer and the gyroscope have new data it reads their six bytes each and
--              publishes the 96 bit sample.
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- address is the register address for CTRL, dataIN / spiDataReady the byte and strobe that come back.
-- statusReg holds the two data available bits of the status register (bit 0 accelerometer, bit 1 gyroscope).
-- dataOUT = accelerometer (bits 95..48) & gyroscope (bits 47..0), each X, Y, Z of two bytes, low byte first.
-- dataReady is high in state s4 only (combinational), so it lasts as long as the state does.
-- 
----------------------------------------------------------------------------------


LIBRARY ieee;
USE ieee.std_logic_1164.all;
USE ieee.std_logic_arith.all;

entity addrSM is
   PORT(
      -- clock and reset
      clk            : IN     std_logic;
      rst            : IN     std_logic;                           -- asynchronous, active high

      -- from the SPI controller (CTRL)
      dataIN         : in     std_logic_vector(7 downto 0);        -- the byte that was read
      spiDataReady   : in     std_logic;                           -- dataIN is a new byte

      -- to the SPI controller (CTRL)
      address        : OUT    std_logic_vector(7 downto 0);        -- register to read next

      -- sample
      dataReady      : OUT    std_logic;                           -- dataOUT is a new sample
      dataOUT        : OUT    std_logic_vector(95 downto 0)        -- accelerometer & gyroscope
   );
end addrSM;

architecture fsm of addrSM is

   -- Architecture Declarations
   TYPE STATE_TYPE IS (s0, s1, s2, s3, s4);
   -- s0 idle
   -- s1 Transitioner
   -- s2 Accelerometer data
   -- s3 Gyre data
   -- s4 Stop state
   SIGNAL current_state : STATE_TYPE ;
   SIGNAL next_state : STATE_TYPE ;

   -- Data Signals
   SIGNAL statusReg  : std_logic_vector(1 downto 0);          -- data available: bit 0 accelerometer, bit 1 gyroscope
   SIGNAL accel      : std_logic_vector(47 downto 0);          -- X, Y, Z, low byte first
   SIGNAL gyro       : std_logic_vector(47 downto 0);          -- X, Y, Z, low byte first



   -- Address ROM: the registers of the IMU, as read below
   type rom_type is array (0 to 15) of std_logic_vector(7 downto 0);
   constant rom : rom_type := (
      x"0F", -- [0]  WHO_AM_I
      x"28", -- [1]  OUTX_L_A
      x"29", -- [2]  OUTX_H_A
      x"2A", -- [3]  OUTY_L_A
      x"2B", -- [4]  OUTY_H_A
      x"2C", -- [5]  OUTZ_L_A
      x"2D", -- [6]  OUTZ_H_A
      x"22", -- [7]  OUTX_L_G
      x"23", -- [8]  OUTX_H_G
      x"24", -- [9]  OUTY_L_G
      x"25", -- [10] OUTY_H_G
      x"26", -- [11] OUTZ_L_G
      x"27", -- [12] OUTZ_H_G
      x"1E", -- [13] STATUS_REG
      x"0F", -- [14] WHO_AM_I
      x"0F"  -- [15] WHO_AM_I
   );
   signal address_index : integer range 0 to 15 := 0;          -- 13 status, 1..6 accelerometer, 7..12 gyroscope

BEGIN
   ----------------------------------------------------------------------------
   clocked : PROCESS(clk, rst)   -- state, register index and the bytes read so far
   ----------------------------------------------------------------------------
   BEGIN
      IF (rst = '1') THEN
         current_state <= s0;
         address_index <= 13;
         statusReg <= "00";
         accel <= (others => '0');
         gyro <= (others => '0');
      ELSIF (rising_edge(clk)) THEN
         current_state <= next_state;

         CASE current_state IS
            WHEN s0 =>                                   -- read the status register
               address_index <= 13;
               IF (spiDataReady = '1') THEN
                  statusReg <= dataIN(1 downto 0);
               END IF;
            WHEN s1 =>                                   -- first the accelerometer, then the gyroscope
               IF (statusReg(0) = '1') THEN
                  address_index <= 1;
               ELSE
                  address_index <= 7;
               END IF;
            WHEN s2 =>                                   -- accelerometer: six bytes, one register after the other
               IF (spiDataReady = '1') THEN
                  accel(8*(address_index-1) + 7 downto 8*(address_index-1)) <= dataIN;
                  IF (address_index < 6) THEN
                        address_index <= address_index + 1;
                  ELSE
                        statusReg(0) <= '0';
                  END IF;
               END IF;
            WHEN s3 =>                                   -- gyroscope: six bytes
               IF (spiDataReady = '1') THEN
                  gyro(8*(address_index-7) + 7 downto 8*(address_index-7)) <= dataIN;
                  IF (address_index < 12) THEN
                        address_index <= address_index + 1;
                  ELSE
                        statusReg(1) <= '0';
                  END IF;
               END IF;
            WHEN s4 =>
               address_index <= 13;
            WHEN OTHERS =>
               NULL;
         END CASE;
      END IF;

   END PROCESS clocked;

   ----------------------------------------------------------------------------
   nextstate : PROCESS (current_state, statusReg)   -- s0 -> s1 -> s2 -> s1 -> s3 -> s4 -> s0
   ----------------------------------------------------------------------------
   BEGIN
      CASE current_state IS
      ------------------------------------------------------------------
      WHEN s0 =>                                   -- wait until both sensors have a new sample
         IF statusReg = "11" THEN
            next_state <= s1;
         ELSE
            next_state <= s0;
         END IF;
      ------------------------------------------------------------------
      WHEN s1 =>
         IF (statusReg(0) = '1') THEN
            next_state <= s2;

         ELSIF (statusReg(1) = '1') THEN
            next_state <= s3;

         ELSE
            next_state <= s4;
         END IF;
      ------------------------------------------------------------------
      WHEN s2 =>
         IF (statusReg(0) = '0') THEN
            next_state <= s1;
         ELSE
            next_state <= s2;
         END IF;
      ------------------------------------------------------------------
      WHEN s3 =>
         IF (statusReg(1) = '0') THEN
            next_state <= s4;
         ELSE
            next_state <= s3;
         END IF;
      ------------------------------------------------------------------
      WHEN s4 =>
         next_state <= s0;
      ------------------------------------------------------------------
      WHEN OTHERS =>
         next_state <= s0;
      END CASE;

   END PROCESS nextstate;

   ----------------------------------------------------------------------------
   output : PROCESS (current_state, accel, gyro)   -- the sample is published in s4
   ----------------------------------------------------------------------------
   BEGIN
      -- Default Assignment
      dataReady <= '0';
      dataOUT <= (others => '0');
      -- Default Assignment To Internals

      -- Combined Actions
      CASE current_state IS
      WHEN s0 =>
         NULL;
      WHEN s1 =>
         NULL;
      WHEN s2 =>
         NULL;
      WHEN s3 =>
         NULL;
      WHEN s4 =>
         dataReady <= '1';
         dataOUT <= (accel & gyro);
      WHEN OTHERS =>
         NULL;
      END CASE;

   END PROCESS output;

   address <= rom(address_index);   -- register address for the SPI controller

end fsm;
