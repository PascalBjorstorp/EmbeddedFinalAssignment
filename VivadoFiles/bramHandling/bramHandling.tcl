# Recorder BRAM and its dedicated writer.
proc create_bramHandling {} {
  create_bd_design bramHandling
  current_bd_design bramHandling

  # Create interface ports
  set BRAM_PORTA [ create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:bram_rtl:1.0 BRAM_PORTA ]
  set_property -dict [ list \
   CONFIG.MASTER_TYPE {BRAM_CTRL} \
   CONFIG.READ_WRITE_MODE {READ_WRITE} \
   ] $BRAM_PORTA


  # Create ports
  set clk [ create_bd_port -dir I -type clk clk ]
  set rst [ create_bd_port -dir I -type rst rst ]
  set sample_data [ create_bd_port -dir I -from 95 -to 0 sample_data ]
  set sample_valid [ create_bd_port -dir I sample_valid ]

  create_bd_cell -type module -reference bram_writer bram_writer_0

  # The calibration writer owns its BRAM port continuously.
  create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 writer_granted
  set_property CONFIG.CONST_VAL 1 [get_bd_cells writer_granted]
  connect_bd_net [get_bd_pins writer_granted/dout] [get_bd_pins bram_writer_0/bram_grant]

  # Create instance: blk_mem_gen_0, and set properties
  set blk_mem_gen_0 [ create_bd_cell -type ip -vlnv xilinx.com:ip:blk_mem_gen:8.4 blk_mem_gen_0 ]
  set_property CONFIG.Memory_Type {True_Dual_Port_RAM} $blk_mem_gen_0


  # Create interface connections
  connect_bd_intf_net -intf_net BRAM_PORTA_0_1 [get_bd_intf_ports BRAM_PORTA] [get_bd_intf_pins blk_mem_gen_0/BRAM_PORTA]

  # Create port connections
  connect_bd_net -net bram_writer_0_bram_addr  [get_bd_pins bram_writer_0/bram_addr] \
  [get_bd_pins blk_mem_gen_0/addrb]
  connect_bd_net -net bram_writer_0_bram_din  [get_bd_pins bram_writer_0/bram_din] \
  [get_bd_pins blk_mem_gen_0/dinb]
  connect_bd_net -net bram_writer_0_bram_en  [get_bd_pins bram_writer_0/bram_en] \
  [get_bd_pins blk_mem_gen_0/enb]
  connect_bd_net -net bram_writer_0_bram_we  [get_bd_pins bram_writer_0/bram_we] \
  [get_bd_pins blk_mem_gen_0/web]
  connect_bd_net -net clk_0_1  [get_bd_ports clk] \
  [get_bd_pins bram_writer_0/clk] \
  [get_bd_pins blk_mem_gen_0/clkb]
  connect_bd_net -net rst_0_1  [get_bd_ports rst] \
  [get_bd_pins bram_writer_0/rst] \
  [get_bd_pins blk_mem_gen_0/rstb]
  connect_bd_net -net sample_data_0_1  [get_bd_ports sample_data] \
  [get_bd_pins bram_writer_0/sample_data]
  connect_bd_net -net sample_valid_0_1  [get_bd_ports sample_valid] \
  [get_bd_pins bram_writer_0/sample_valid]

  validate_bd_design
  save_bd_design
}
create_bramHandling
