# Exported from GestureIntegration_v2 with Vivado 2026.1 after installing
# the direct-input SNNClassify IP (revision 2114910749 in that project).
# The SNN class adapter maps its 1..5 predictions to the shared 0..4 bus.
if {![llength [get_ipdefs -quiet -all xilinx.com:hls:SNNClassify:1.0]]} {
    error "Add the packaged direct-input SNNClassify IP repository to this project before sourcing SNN.tcl."
}
if {![can_resolve_reference snn_class_index]} {
    set adapter [file join [file dirname [file normalize [info script]]] snn_class_index.vhd]
    add_files -norecurse $adapter
    update_compile_order -fileset sources_1
}

create_bd_design SNN
current_bd_design SNN

# Create ports
set clk [ create_bd_port -dir I -type clk -freq_hz 125000000 clk ]
set_property -dict [ list \
 CONFIG.ASSOCIATED_RESET {rst_n} \
 ] $clk
set rst_n [ create_bd_port -dir I -type rst rst_n ]
set_property -dict [ list \
 CONFIG.POLARITY {ACTIVE_LOW} \
 ] $rst_n
set nn_data [ create_bd_port -dir I -from 95 -to 0 nn_data ]
set nn_valid [ create_bd_port -dir I nn_valid ]
set nn_ready [ create_bd_port -dir O nn_ready ]
set nn_result_valid [ create_bd_port -dir O nn_result_valid ]
set nn_class [ create_bd_port -dir O -from 2 -to 0 nn_class ]

# Create instance: SNNClassify_0, and set properties
set SNNClassify_0 [ create_bd_cell -type ip -vlnv xilinx.com:hls:SNNClassify:1.0 SNNClassify_0 ]

# Create instance: ClassIndex, and set properties
create_bd_cell -type module -reference snn_class_index ClassIndex

# Create port connections
connect_bd_net -net ClassIndex_class_index  [get_bd_pins ClassIndex/class_index] \
[get_bd_ports nn_class]
connect_bd_net -net SNNClassify_0_prediction  [get_bd_pins SNNClassify_0/prediction] \
[get_bd_pins ClassIndex/prediction]
connect_bd_net -net SNNClassify_0_prediction_ap_vld  [get_bd_pins SNNClassify_0/prediction_ap_vld] \
[get_bd_ports nn_result_valid]
connect_bd_net -net SNNClassify_0_samples_TREADY  [get_bd_pins SNNClassify_0/samples_TREADY] \
[get_bd_ports nn_ready]
connect_bd_net -net clk_1  [get_bd_ports clk] \
[get_bd_pins SNNClassify_0/ap_clk]
connect_bd_net -net nn_data_1  [get_bd_ports nn_data] \
[get_bd_pins SNNClassify_0/samples_TDATA]
connect_bd_net -net nn_valid_1  [get_bd_ports nn_valid] \
[get_bd_pins SNNClassify_0/samples_TVALID]
connect_bd_net -net rst_n_1  [get_bd_ports rst_n] \
[get_bd_pins SNNClassify_0/ap_rst_n]

regenerate_bd_layout
validate_bd_design
save_bd_design
