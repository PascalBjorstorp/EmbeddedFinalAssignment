# First real reconfigurable module: geometry_features -> geometry_cnn.
create_bd_design GeoCNN
current_bd_design GeoCNN
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
foreach {name dir width} {nn_start I 1 nn_data I 96 nn_valid I 1 nn_ready O 1 nn_idle O 1 nn_result_valid O 1 nn_class O 3} {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
}
create_bd_cell -type module -reference nn_interface NNHandshake
create_bd_cell -type ip -vlnv xilinx.com:hls:geometry_features:1.0 Features
create_bd_cell -type ip -vlnv xilinx.com:hls:geometry_cnn:1.0 CNN
connect_bd_intf_net [get_bd_intf_pins Features/features] [get_bd_intf_pins CNN/features]
connect_bd_net [get_bd_ports clk] [get_bd_pins NNHandshake/clk] [get_bd_pins Features/ap_clk] [get_bd_pins CNN/ap_clk]
connect_bd_net [get_bd_ports rst] [get_bd_pins NNHandshake/rst]
connect_bd_net [get_bd_pins NNHandshake/hls_reset_n] [get_bd_pins Features/ap_rst_n] [get_bd_pins CNN/ap_rst_n]
foreach p {nn_start nn_valid nn_ready nn_idle nn_result_valid nn_class} {
    connect_bd_net [get_bd_ports $p] [get_bd_pins NNHandshake/$p]
}
connect_bd_net [get_bd_ports nn_data] [get_bd_pins Features/window_TDATA]
connect_bd_net [get_bd_pins NNHandshake/hls_valid] [get_bd_pins Features/window_TVALID]
connect_bd_net [get_bd_pins Features/window_TREADY] [get_bd_pins NNHandshake/hls_ready]
connect_bd_net [get_bd_pins CNN/predicted] [get_bd_pins NNHandshake/hls_class]
connect_bd_net [get_bd_pins CNN/predicted_ap_vld] [get_bd_pins NNHandshake/hls_result_valid]
regenerate_bd_layout
validate_bd_design
save_bd_design
