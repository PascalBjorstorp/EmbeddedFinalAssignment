# AMD DFX Controller + ICAP arbiter, as used in Assignment 2.
create_bd_design DFX
current_bd_design DFX
foreach {name freq} {clk 125000000 icap_clk 100000000} {
    create_bd_port -dir I -type clk $name
    set_property CONFIG.FREQ_HZ $freq [get_bd_ports $name]
}
foreach name {rst_n icap_rst_n capture_rst} {
    create_bd_port -dir I -type rst $name
    set_property CONFIG.POLARITY [expr {$name eq "capture_rst" ? "ACTIVE_HIGH" : "ACTIVE_LOW"}] [get_bd_ports $name]
}
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_REG
set_property -dict [list CONFIG.PROTOCOL AXI4LITE CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32] [get_bd_intf_ports S_AXI_REG]
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_AXI_MEM
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32 CONFIG.READ_WRITE_MODE READ_ONLY] [get_bd_intf_ports M_AXI_MEM]
set_property CONFIG.ASSOCIATED_BUSIF S_AXI_REG:M_AXI_MEM [get_bd_ports clk]
create_bd_cell -type ip -vlnv xilinx.com:ip:dfx_controller:1.0 Controller
set_property CONFIG.ALL_PARAMS {BVT 1 HAS_AXI_LITE_IF 1 RESET_ACTIVE_LEVEL 0 CP_FIFO_DEPTH 32 CP_FIFO_TYPE lutram CDC_STAGES 6 CP_FAMILY 7series CP_ARBITRATION_PROTOCOL 1 CP_COMPRESSION 0 VS {network {ID 0 NAME network RM {geo {ID 0 NAME geo BS {0 {ID 0 ADDR 0 SIZE 0 CLEAR 0}}} direct {ID 1 NAME direct BS {0 {ID 0 ADDR 0 SIZE 0 CLEAR 0}}} snn {ID 2 NAME snn BS {0 {ID 0 ADDR 0 SIZE 0 CLEAR 0}}}} POR_RM geo NUM_TRIGGERS_ALLOCATED 4 NUM_HW_TRIGGERS 3}}} [get_bd_cells Controller]
create_bd_cell -type ip -vlnv xilinx.com:ip:icap_arb:1.0 ICAP
connect_bd_intf_net [get_bd_intf_pins Controller/ICAP] [get_bd_intf_pins ICAP/S00_ICAP]
# The two IPs expose different arbitration interface VLNVs; connect the three pins as in Assignment 2.
foreach {a b} {cap_req s00_cap_req cap_gnt s00_cap_gnt cap_rel s00_cap_rel} {
    connect_bd_net [get_bd_pins Controller/$a] [get_bd_pins ICAP/$b]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 Registers
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 2] [get_bd_cells Registers]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 Arm
set_property -dict [list CONFIG.C_GPIO_WIDTH 1 CONFIG.C_ALL_OUTPUTS 1 CONFIG.C_DOUT_DEFAULT 0x00000000] [get_bd_cells Arm]
connect_bd_intf_net [get_bd_intf_ports S_AXI_REG] [get_bd_intf_pins Registers/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins Registers/M00_AXI] [get_bd_intf_pins Controller/s_axi_reg]
connect_bd_intf_net [get_bd_intf_pins Registers/M01_AXI] [get_bd_intf_pins Arm/S_AXI]
connect_bd_intf_net [get_bd_intf_pins Controller/M_AXI_MEM] [get_bd_intf_ports M_AXI_MEM]
create_bd_cell -type module -reference dfx_control Control
create_bd_cell -type module -reference nn_isolation Isolation
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilvector_logic:1.0 reset_high
set_property -dict [list CONFIG.C_OPERATION not CONFIG.C_SIZE 1] [get_bd_cells reset_high]
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 zero
set_property CONFIG.CONST_VAL 0 [get_bd_cells zero]
connect_bd_net [get_bd_pins zero/dout] [get_bd_pins Controller/vsm_network_rm_shutdown_ack]
connect_bd_net [get_bd_ports rst_n] [get_bd_pins reset_high/Op1] [get_bd_pins Controller/reset] [get_bd_pins Registers/aresetn] [get_bd_pins Arm/s_axi_aresetn]
connect_bd_net [get_bd_pins reset_high/Res] [get_bd_pins Control/rst]
connect_bd_net [get_bd_ports clk] [get_bd_pins Controller/clk] [get_bd_pins Registers/aclk] [get_bd_pins Arm/s_axi_aclk] [get_bd_pins Control/clk]
connect_bd_net [get_bd_ports icap_clk] [get_bd_pins Controller/icap_clk] [get_bd_pins ICAP/icap_clk] [get_bd_pins ICAP/s00_axi_aclk]
connect_bd_net [get_bd_ports icap_rst_n] [get_bd_pins Controller/icap_reset] [get_bd_pins ICAP/s00_axi_aresetn]
connect_bd_net [get_bd_ports capture_rst] [get_bd_pins Control/capture_rst]
connect_bd_net [get_bd_pins Arm/gpio_io_o] [get_bd_pins Control/armed]
foreach {a b} {triggers hw_triggers rm_decouple rm_decouple rm_resetn rm_reset event_error event_error} {
    connect_bd_net [get_bd_pins Control/$a] [get_bd_pins Controller/vsm_network_$b]
}
connect_bd_net [get_bd_pins Control/isolate] [get_bd_pins Isolation/isolate]
foreach {p dir width} {cfg_request I 1 cfg_target I 2 cfg_ready O 1 cfg_done O 1 cfg_error O 1 partition_rst O 1} {
    if {$width == 1} {create_bd_port -dir $dir $p} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $p}
    connect_bd_net [get_bd_ports $p] [get_bd_pins Control/$p]
}
foreach {p dir width} {
    nn_start I 1 nn_valid I 1 nn_data I 96 nn_ready O 1 nn_idle O 1 nn_result_valid O 1 nn_class O 3
    rp_start O 1 rp_valid O 1 rp_data O 96 rp_ready I 1 rp_idle I 1 rp_result_valid I 1 rp_class I 3
} {
    if {$width == 1} {create_bd_port -dir $dir $p} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $p}
    connect_bd_net [get_bd_ports $p] [get_bd_pins Isolation/$p]
}
# Registers are mapped from the top-level PS address space.
assign_bd_address -offset 0x40020000 -range 0x1000 [get_bd_addr_segs Controller/s_axi_reg/Reg]
assign_bd_address -offset 0x40030000 -range 0x1000 [get_bd_addr_segs Arm/S_AXI/Reg]
regenerate_bd_layout
validate_bd_design
save_bd_design
