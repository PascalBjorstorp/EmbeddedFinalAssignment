# Reconfigurable modules CNN_NN (direct CNN) and SNN_NN (SNN), one HLS core each. They use GeoCNN's boundary: the free
# running ready/valid stream (96-bit Q12 samples in, zero-based 3-bit class and its valid pulse out), clock, reset (low).
# class: the core's class output; one_based: the core counts from 1 and goes through snn_class.vhd.
proc single_core_rm {design vlnv class one_based} {
    create_bd_design $design
    current_bd_design $design
    create_bd_port -dir I -type clk clk
    set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
    create_bd_port -dir I -type rst rst_n
    set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports rst_n]
    foreach {name dir width} {nn_data I 96 nn_valid I 1 nn_ready O 1 nn_result_valid O 1 nn_class O 3} {
        if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
    }
    create_bd_cell -type ip -vlnv $vlnv Network
    foreach {port core} [list clk ap_clk rst_n ap_rst_n nn_data samples_TDATA nn_valid samples_TVALID \
                             nn_ready samples_TREADY nn_result_valid ${class}_ap_vld] {
        connect_bd_net [get_bd_ports $port] [get_bd_pins Network/$core]
    }
    if {$one_based} {
        create_bd_cell -type module -reference snn_class ZeroBased
        connect_bd_net [get_bd_pins Network/$class] [get_bd_pins ZeroBased/prediction]
        connect_bd_net [get_bd_pins ZeroBased/nn_class] [get_bd_ports nn_class]
    } else {
        connect_bd_net [get_bd_pins Network/$class] [get_bd_ports nn_class]
    }
    regenerate_bd_layout
    validate_bd_design
    save_bd_design
}

single_core_rm CNN_NN xilinx.com:hls:direct_cnn:1.0 predicted 0
single_core_rm SNN_NN xilinx.com:hls:SNNClassify:1.0 prediction 1
