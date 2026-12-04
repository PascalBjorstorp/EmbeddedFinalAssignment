
LIBRARY ieee;
USE ieee.std_logic_1164.all;
USE ieee.std_logic_arith.all;

entity addrSM is
   PORT( 
      clk            : IN     std_logic;
      rst            : IN     std_logic;
      dataIN         : in     std_logic_vector(7 downto 0);
      spiDataReady   : in     std_logic;
      address        : OUT    std_logic_vector(7 downto 0);
      dataReady      : OUT    std_logic;
      dataOUT        : OUT    std_logic_vector(95 downto 0)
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
   SIGNAL statusReg  : std_logic_vector(1 downto 0);
   SIGNAL accel      : std_logic_vector(47 downto 0);
   SIGNAL gyro       : std_logic_vector(47 downto 0);



   -- Address ROM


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
   signal address_index : integer range 0 to 15 := 0;

BEGIN
 ----------------------------------------------------------------------------
   clocked : PROCESS(clk, rst)
   ----------------------------------------------------------------------------
   BEGIN
      IF (rst = '1') THEN
         current_state <= s0;
         address_index <= 0;
         statusReg <= "00";
         accel <= (others => '0');
         gyro <= (others => '0');
      ELSIF (rising_edge(clk)) THEN
         current_state <= next_state;

         CASE current_state IS
            WHEN s0 =>
               address_index <= 13;
               IF (spiDataReady = '1') THEN
                  statusReg <= dataIN(1 downto 0);
               END IF;
            WHEN s1 =>
               IF (statusReg(0) = '1') THEN
                  address_index <= 1;
               ELSE
                  address_index <= 7;
               END IF;
            WHEN s2 =>
               IF (spiDataReady = '1') THEN
                  accel(8*(address_index-1) + 7 downto 8*(address_index-1)) <= dataIN;
                  IF (address_index < 6) THEN
                        address_index <= address_index + 1;
                  ELSE
                        statusReg(0) <= '0';
                  END IF;
               END IF;
            WHEN s3 =>
               IF (spiDataReady = '1') THEN
                  gyro(8*(address_index-7) + 7 downto 8*(address_index-7)) <= dataIN;
                  IF (address_index < 12) THEN
                        address_index <= address_index + 1;
                  ELSE
                        statusReg(1) <= '0';
                  END IF;
               END IF;
            WHEN s4 =>
               NULL;
            WHEN OTHERS =>
               NULL;
         END CASE;
      END IF;

   END PROCESS clocked;

   ----------------------------------------------------------------------------
   nextstate : PROCESS (current_state, statusReg)
   ----------------------------------------------------------------------------
   BEGIN
      CASE current_state IS
      ------------------------------------------------------------------
      WHEN s0 =>
         IF ((statusReg(0) = '1') OR (statusReg(1) = '1')) THEN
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
   output : PROCESS (current_state)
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

   address <= rom(address_index);

end fsm;
