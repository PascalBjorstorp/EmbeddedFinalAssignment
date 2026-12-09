# Wire the four acquisition block design containers.
proc create_IMU_data_transmitter {} {
  create_bd_design IMU_data_transmitter
  current_bd_design IMU_data_transmitter

  set_property -dict [list \
  SRC_RM_MAP./bramHandling_0.bramHandling {bramHandling_inst_0} \
  SRC_RM_MAP./ps_side_0.ps_side {ps_side_inst_0} \
  SRC_RM_MAP./DataHandler_0.DataHandler {DataHandler_inst_0} \
  SRC_RM_MAP./IMU_Data_fetcher_0.IMU_Data_fetcher {IMU_Data_fetcher_inst_0} \
] [get_bd_designs IMU_data_transmitter]


  # Create interface ports
  set FIXED_IO [ create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO ]

  set DDR [ create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR ]


  # Create ports
  set CS [ create_bd_port -dir O CS ]
  set led [ create_bd_port -dir O -from 7 -to 0 led ]
  set MOSI [ create_bd_port -dir O MOSI ]
  set SCLK [ create_bd_port -dir O SCLK ]
  set MISO [ create_bd_port -dir I MISO ]
  set sysclk [ create_bd_port -dir I -type clk sysclk ]
  set_property -dict [ list \
   CONFIG.FREQ_HZ {125000000} \
   CONFIG.PHASE {0.000} \
 ] $sysclk
  set rst [ create_bd_port -dir I -type rst rst ]
  set_property -dict [ list \
   CONFIG.POLARITY {ACTIVE_HIGH} \
 ] $rst
  set en [ create_bd_port -dir I en ]
  set sel [ create_bd_port -dir I -from 1 -to 0 sel ]

  # Create instance: IMU_Data_fetcher_0, and set properties
  set IMU_Data_fetcher_0 [ create_bd_cell -type container -reference IMU_Data_fetcher IMU_Data_fetcher_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {IMU_Data_fetcher.bd} \
    CONFIG.ACTIVE_SYNTH_BD {IMU_Data_fetcher.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {IMU_Data_fetcher.bd} \
    CONFIG.LIST_SYNTH_BD {IMU_Data_fetcher.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $IMU_Data_fetcher_0


  set_property SELECTED_SIM_MODEL rtl  $IMU_Data_fetcher_0

  # Create instance: DataHandler_0, and set properties
  set DataHandler_0 [ create_bd_cell -type container -reference DataHandler DataHandler_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {DataHandler.bd} \
    CONFIG.ACTIVE_SYNTH_BD {DataHandler.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {DataHandler.bd} \
    CONFIG.LIST_SYNTH_BD {DataHandler.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $DataHandler_0


  set_property SELECTED_SIM_MODEL rtl  $DataHandler_0

  # Create instance: ps_side_0, and set properties
  set ps_side_0 [ create_bd_cell -type container -reference ps_side ps_side_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {ps_side.bd} \
    CONFIG.ACTIVE_SYNTH_BD {ps_side.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {ps_side.bd} \
    CONFIG.LIST_SYNTH_BD {ps_side.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $ps_side_0


  set_property SELECTED_SIM_MODEL rtl  $ps_side_0

  # Create instance: bramHandling_0, and set properties
  set bramHandling_0 [ create_bd_cell -type container -reference bramHandling bramHandling_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {bramHandling.bd} \
    CONFIG.ACTIVE_SYNTH_BD {bramHandling.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {bramHandling.bd} \
    CONFIG.LIST_SYNTH_BD {bramHandling.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $bramHandling_0


  set_property SELECTED_SIM_MODEL rtl  $bramHandling_0

  # Create interface connections
  connect_bd_intf_net -intf_net ps_side_0_BRAM_PORTA [get_bd_intf_pins ps_side_0/BRAM_PORTA] [get_bd_intf_pins bramHandling_0/BRAM_PORTA]
  connect_bd_intf_net -intf_net ps_side_0_DDR [get_bd_intf_ports DDR] [get_bd_intf_pins ps_side_0/DDR]
  connect_bd_intf_net -intf_net ps_side_0_FIXED_IO [get_bd_intf_ports FIXED_IO] [get_bd_intf_pins ps_side_0/FIXED_IO]

  # Create port connections
  connect_bd_net -net IMU_Data_fetcher_0_CS  [get_bd_pins IMU_Data_fetcher_0/CS] \
  [get_bd_ports CS]
  connect_bd_net -net IMU_Data_fetcher_0_MOSI  [get_bd_pins IMU_Data_fetcher_0/MOSI] \
  [get_bd_ports MOSI]
  connect_bd_net -net IMU_Data_fetcher_0_SCLK  [get_bd_pins IMU_Data_fetcher_0/SCLK] \
  [get_bd_ports SCLK]
  connect_bd_net -net IMU_Data_fetcher_0_led  [get_bd_pins IMU_Data_fetcher_0/led] \
  [get_bd_ports led]
  connect_bd_net -net MISO_0_1  [get_bd_ports MISO] \
  [get_bd_pins IMU_Data_fetcher_0/MISO]
  connect_bd_net -net fetch_clk [get_bd_pins IMU_Data_fetcher_0/clk_out] [get_bd_pins DataHandler_0/fetch_clk]
  connect_bd_net -net activate_1  [get_bd_pins IMU_Data_fetcher_0/dataReady] \
  [get_bd_pins DataHandler_0/activate]
  connect_bd_net -net data_in_1  [get_bd_pins IMU_Data_fetcher_0/dataOUT] \
  [get_bd_pins DataHandler_0/data_in]
  connect_bd_net -net en_0_1  [get_bd_ports en] \
  [get_bd_pins IMU_Data_fetcher_0/en]
  connect_bd_net -net DataHandler_0_data_out  [get_bd_pins DataHandler_0/data_out] \
  [get_bd_pins bramHandling_0/sample_data]
  connect_bd_net -net DataHandler_0_data_ready  [get_bd_pins DataHandler_0/data_ready] \
  [get_bd_pins bramHandling_0/sample_valid]
  connect_bd_net -net rst_0_1  [get_bd_ports rst] \
  [get_bd_pins IMU_Data_fetcher_0/rst] \
  [get_bd_pins bramHandling_0/rst] \
  [get_bd_pins DataHandler_0/rst]
  connect_bd_net -net sel_0_1  [get_bd_ports sel] \
  [get_bd_pins DataHandler_0/sel]
  connect_bd_net -net sysclk_0_1  [get_bd_ports sysclk] \
  [get_bd_pins IMU_Data_fetcher_0/sysclk] \
  [get_bd_pins bramHandling_0/clk] \
  [get_bd_pins DataHandler_0/clk]

  # Create address segments
  assign_bd_address -offset 0x40000000 -range 0x00002000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs ps_side_0/axi_bram_ctrl_0/S_AXI/Mem0] -force

  validate_bd_design
  save_bd_design
}
create_IMU_data_transmitter
