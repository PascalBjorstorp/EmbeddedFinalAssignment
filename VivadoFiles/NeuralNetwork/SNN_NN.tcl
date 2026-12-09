# The SNN core is free-running and reports 1..5. Match the shared DFX class bus.
set class_index_source [file join [file dirname [file normalize [info script]]] snn_class_index.vhd]
if {![llength [get_files -quiet $class_index_source]]} {
    add_files -norecurse $class_index_source
}
create_bd_design SNN_NN
current_bd_design SNN_NN
create_bd_port -dir I -type clk clk
set_property -dict [list CONFIG.FREQ_HZ 125000000 CONFIG.ASSOCIATED_RESET rst_n] [get_bd_ports clk]
create_bd_port -dir I -type rst rst_n
set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports rst_n]
foreach {name dir width} {nn_data I 96 nn_valid I 1 nn_ready O 1 nn_result_valid O 1 nn_class O 3} {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
}
create_bd_cell -type ip -vlnv xilinx.com:hls:SNNClassify:1.0 SNNClassify_0
create_bd_cell -type module -reference snn_class_index ClassIndex
foreach {port pin} {
    clk ap_clk
    rst_n ap_rst_n
    nn_data samples_TDATA
    nn_valid samples_TVALID
    nn_ready samples_TREADY
    nn_result_valid prediction_ap_vld
} {
    connect_bd_net [get_bd_ports $port] [get_bd_pins SNNClassify_0/$pin]
}
connect_bd_net [get_bd_pins SNNClassify_0/prediction] [get_bd_pins ClassIndex/prediction]
connect_bd_net [get_bd_pins ClassIndex/class_index] [get_bd_ports nn_class]
regenerate_bd_layout
validate_bd_design
save_bd_design
