# First real reconfigurable module: geometry_features -> geometry_cnn. The boundary is the free running ready/valid stream
# of the HLS cores: the samples in, the class and its valid pulse out, and the reset (low) from dfx_control.
create_bd_design GeoCNN
current_bd_design GeoCNN
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type rst rst_n
set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports rst_n]
foreach {name dir width} {nn_data I 96 nn_valid I 1 nn_ready O 1 nn_result_valid O 1 nn_class O 3} {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
}
create_bd_cell -type ip -vlnv xilinx.com:hls:geometry_features:1.0 Features
create_bd_cell -type ip -vlnv xilinx.com:hls:geometry_cnn:1.0 CNN
connect_bd_intf_net [get_bd_intf_pins Features/features] [get_bd_intf_pins CNN/features]
connect_bd_net [get_bd_ports clk] [get_bd_pins Features/ap_clk] [get_bd_pins CNN/ap_clk]
connect_bd_net [get_bd_ports rst_n] [get_bd_pins Features/ap_rst_n] [get_bd_pins CNN/ap_rst_n]
connect_bd_net [get_bd_ports nn_data] [get_bd_pins Features/window_TDATA]
connect_bd_net [get_bd_ports nn_valid] [get_bd_pins Features/window_TVALID]
connect_bd_net [get_bd_pins Features/window_TREADY] [get_bd_ports nn_ready]
connect_bd_net [get_bd_pins CNN/predicted] [get_bd_ports nn_class]
connect_bd_net [get_bd_pins CNN/predicted_ap_vld] [get_bd_ports nn_result_valid]
regenerate_bd_layout
validate_bd_design
save_bd_design
