# Exported from GestureIntegration_v2 (Direct_CNN) with Vivado 2026.1.
create_bd_design Direct_CNN
current_bd_design Direct_CNN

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

# Create instance: direct_cnn_0, and set properties
set direct_cnn_0 [ create_bd_cell -type ip -vlnv xilinx.com:hls:direct_cnn:1.0 direct_cnn_0 ]

# Create port connections
connect_bd_net -net clk_1  [get_bd_ports clk] \
[get_bd_pins direct_cnn_0/ap_clk]
connect_bd_net -net direct_cnn_0_predicted  [get_bd_pins direct_cnn_0/predicted] \
[get_bd_ports nn_class]
connect_bd_net -net direct_cnn_0_predicted_ap_vld  [get_bd_pins direct_cnn_0/predicted_ap_vld] \
[get_bd_ports nn_result_valid]
connect_bd_net -net direct_cnn_0_samples_TREADY  [get_bd_pins direct_cnn_0/samples_TREADY] \
[get_bd_ports nn_ready]
connect_bd_net -net nn_data_1  [get_bd_ports nn_data] \
[get_bd_pins direct_cnn_0/samples_TDATA]
connect_bd_net -net nn_valid_1  [get_bd_ports nn_valid] \
[get_bd_pins direct_cnn_0/samples_TVALID]
connect_bd_net -net rst_n_1  [get_bd_ports rst_n] \
[get_bd_pins direct_cnn_0/ap_rst_n]

regenerate_bd_layout
validate_bd_design
save_bd_design
