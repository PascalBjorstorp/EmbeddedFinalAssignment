----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 11/17/2020 01:33:28 PM
-- Design Name: 
-- Module Name: CTRL - Behavioral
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


library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
USE ieee.std_logic_arith.all;

-- Uncomment the following library declaration if using
-- arithmetic functions with Signed or Unsigned values
--use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity CTRL is
    Port ( clk : in STD_LOGIC;
           rst : in STD_LOGIC;
           en : in STD_LOGIC;
--           next_reg: in STD_LOGIC;
           addr1 : in STD_LOGIC_VECTOR (7 downto 0);
           
           data1 : out STD_LOGIC_VECTOR (7 downto 0);
           data_ready : out STD_LOGIC;
           cs : out STD_LOGIC;
           SCLK : out STD_LOGIC;
           MOSI : out STD_LOGIC;
           MISO : in STD_LOGIC);
end CTRL;

architecture fsm_ctrl of CTRL is

   -- Architecture Declarations
   signal addr_reg, data_reg :std_logic_vector(7 downto 0);
   signal addr_reg_conf : std_logic_vector(15 downto 0);
   signal count :unsigned(2 downto 0);
   signal count_conf :unsigned(3 downto 0);
   
   -- Configure accel and gyro
   type conf_rom_type is array (0 to 2) of std_logic_vector(15 downto 0);
    constant conf_rom : conf_rom_type := (
        x"1244", -- Enable BDU and automatic address increment
        x"1070", -- Accelerometer: 833 Hz
        x"1170"  -- Gyroscope: 833 Hz
    );
    
    signal conf_index : integer range conf_rom'low
                                  to conf_rom'high := 0;
  -- signal count_long :unsigned(27 downto 0);
      
   signal conf_flag: std_logic:='0';
   -- Read back WHO_AM_I and the three configuration registers before acquisition.
   type verify_rom_type is array (0 to 3) of std_logic_vector(15 downto 0);
   constant verify_rom : verify_rom_type := (x"0F6C", x"1244", x"1070", x"1170");
   signal verify_index : integer range 0 to 3 := 0;
   signal verified : std_logic := '0';
   TYPE STATE_TYPE IS (
      s0,
      s1,
      s2,
      s3,
      s4,
      s5,
      s6,
      s_conf_1,
      s_conf_2,
      s_conf_3, --delay 15
      s_error
   );

   -- State vector declaration
   ATTRIBUTE state_vector : string;
   ATTRIBUTE state_vector OF fsm_ctrl : ARCHITECTURE IS "current_state" ;


   -- Declare current and next state signals
   SIGNAL current_state : STATE_TYPE ;
   SIGNAL next_state : STATE_TYPE ;


begin

   ----------------------------------------------------------------------------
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
         WHEN s0 =>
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
         WHEN s1 =>
            if verified = '0' then
                addr_reg <= '1' & verify_rom(verify_index)(14 downto 8);
            else
                addr_reg <= '1' & addr1(6 downto 0);
            end if;
           --addr_reg <= '1' & "0110100";
         WHEN s2 =>
            addr_reg <= addr_reg(6 downto 0) & '0';
            count <= count +1;
         WHEN s3 =>
             count <= count +1;
         WHEN s4 =>
            data_reg <= data_reg(6 downto 0) & MISO ;
            count <= count +1;             
            
         WHEN s5 =>
            if verified = '0' and data_reg = verify_rom(verify_index)(7 downto 0) then
                if verify_index = verify_rom'high then
                    verified <= '1';
                else
                    verify_index <= verify_index + 1;
                end if;
            end if;
         WHEN s_conf_1 =>
            addr_reg_conf <= conf_rom(conf_index);
            count_conf <= (others => '0');
         WHEN s_conf_2 =>
            addr_reg_conf <= addr_reg_conf(14 downto 0) & '0';
            count_conf <= count_conf +1;        
         WHEN s_conf_3 =>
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
      WHEN s0 =>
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
       
      WHEN s5 =>
            if verified = '0' and data_reg /= verify_rom(verify_index)(7 downto 0) then
                next_state <= s_error;
            else
                next_state <= s6;
            end if;
      WHEN s_error =>
            next_state <= s_error; -- Reset BTN0 to retry a failed configuration.
      WHEN s6 =>
 --       IF (next_reg = '1' ) THEN
            next_state <= s0;
 --       ELSE
   --       next_state <= s6;
   --      END IF;
 --configuration phase     
      
      WHEN s_conf_1 =>
            next_state <= s_conf_2; 
                
      WHEN s_conf_2 =>
         IF (count_conf = 15) THEN
            next_state <= s_conf_3;
         ELSE
            next_state <= s_conf_2;
         END IF;
         
      WHEN s_conf_3 =>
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
      WHEN s0 =>
         cs<= '1';
         MOSI<='0';
         data1 <= (others=>'0');
         SCLK<='0';
         data_ready <='0';
      WHEN s1 =>
         cs<= '0';
         SCLK <= '0';
      WHEN s2 =>
         MOSI<= addr_reg(7);
         SCLK <= not clk;
         cs<= '0'; 
      WHEN s3 =>
         SCLK <= '0';
         cs<= '0';  
      WHEN s4 =>
         SCLK<= not clk;
         cs<= '0';  
      WHEN s5 =>
         SCLK <= '0';
         data1<=data_reg; 
         data_ready <= verified;
       WHEN s6 =>
         SCLK<='0';
         data1<=data_reg; 
         data_ready <='0';  

       WHEN s_conf_1 =>
         cs<= '0';   
         SCLK <= '0';

       WHEN s_conf_2 =>
         MOSI<= addr_reg_conf(15);
         SCLK <= not clk;
         cs<= '0';        
       WHEN s_conf_3 =>
         SCLK<='0';
         cs <= '1';
         
              
      WHEN s_error =>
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
