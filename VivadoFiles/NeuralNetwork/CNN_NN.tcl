# Direct CNN reconfigurable module. Its boundary matches GeoCNN and SNN_NN.
create_bd_design CNN_NN
current_bd_design CNN_NN
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
foreach {name dir width} {nn_start I 1 nn_data I 96 nn_valid I 1 nn_ready O 1 nn_idle O 1 nn_result_valid O 1 nn_class O 3} {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
}

create_bd_cell -type module -reference nn_interface NNHandshake
# Direct CNN already emits zero-based classes.
set_property CONFIG.ONE_BASED_CLASS false [get_bd_cells NNHandshake]
create_bd_cell -type ip -vlnv xilinx.com:hls:direct_cnn:1.0 DirectCNN
connect_bd_net [get_bd_ports clk] [get_bd_pins NNHandshake/clk] [get_bd_pins DirectCNN/ap_clk]
connect_bd_net [get_bd_ports rst] [get_bd_pins NNHandshake/rst]
foreach pin {nn_start nn_valid nn_ready nn_idle nn_result_valid nn_class} {
    connect_bd_net [get_bd_ports $pin] [get_bd_pins NNHandshake/$pin]
}
connect_bd_net [get_bd_ports nn_data] [get_bd_pins DirectCNN/samples_TDATA]
foreach {handshake core} {
    hls_reset_n ap_rst_n
    hls_valid samples_TVALID
    hls_ready samples_TREADY
    hls_class predicted
    hls_result_valid predicted_ap_vld
} {
    connect_bd_net [get_bd_pins NNHandshake/$handshake] [get_bd_pins DirectCNN/$core]
}
regenerate_bd_layout
validate_bd_design
save_bd_design
