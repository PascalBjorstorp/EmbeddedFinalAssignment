# Full-rate raw/FIR/IIR selection inside DataHandler.
proc create_filter_selector {name} {
    set parent [current_bd_instance .]
    set cell [create_bd_cell -type hier $name]
    current_bd_instance $cell
    create_bd_pin -dir I -type clk clk
    set_property CONFIG.FREQ_HZ 125000000 [get_bd_pins clk]
    create_bd_pin -dir I -type rst rst
    set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_pins rst]
    create_bd_pin -dir I -from 95 -to 0 raw_data
    create_bd_pin -dir I raw_valid
    create_bd_pin -dir I -from 95 -to 0 data_in
    create_bd_pin -dir I activate
    create_bd_pin -dir I -from 1 -to 0 sel
    create_bd_pin -dir O -from 95 -to 0 data_out
    create_bd_pin -dir O data_ready
    create_bd_pin -dir O filtered_ready
    create_bd_cell -type ip -vlnv xilinx.com:hls:FIR_lowpass:1.0 FIR_lowpass_0
    create_bd_cell -type ip -vlnv xilinx.com:hls:IIR_lowpass:1.0 IIR_lowpass_0
    create_bd_cell -type module -reference MUX_3_to_1 MUX_3_to_1_0
    connect_bd_net [get_bd_pins clk] [get_bd_pins FIR_lowpass_0/ap_clk] [get_bd_pins IIR_lowpass_0/ap_clk]
    connect_bd_net [get_bd_pins rst] [get_bd_pins FIR_lowpass_0/ap_rst] [get_bd_pins IIR_lowpass_0/ap_rst]
    connect_bd_net [get_bd_pins data_in] [get_bd_pins FIR_lowpass_0/data_in] [get_bd_pins IIR_lowpass_0/data_in]
    connect_bd_net [get_bd_pins activate] [get_bd_pins FIR_lowpass_0/activate] [get_bd_pins IIR_lowpass_0/activate]
    connect_bd_net [get_bd_pins raw_data] [get_bd_pins MUX_3_to_1_0/data_in1]
    connect_bd_net [get_bd_pins raw_valid] [get_bd_pins MUX_3_to_1_0/data_ready1]
    connect_bd_net [get_bd_pins FIR_lowpass_0/data_out] [get_bd_pins MUX_3_to_1_0/data_in2]
    connect_bd_net [get_bd_pins FIR_lowpass_0/data_ready] [get_bd_pins MUX_3_to_1_0/data_ready2]
    connect_bd_net [get_bd_pins IIR_lowpass_0/data_out] [get_bd_pins MUX_3_to_1_0/data_in3]
    connect_bd_net [get_bd_pins IIR_lowpass_0/data_ready] [get_bd_pins MUX_3_to_1_0/data_ready3]
    connect_bd_net [get_bd_pins sel] [get_bd_pins MUX_3_to_1_0/sel]
    connect_bd_net [get_bd_pins MUX_3_to_1_0/data_out] [get_bd_pins data_out]
    connect_bd_net [get_bd_pins MUX_3_to_1_0/data_ready_out] [get_bd_pins data_ready]
    connect_bd_net [get_bd_pins MUX_3_to_1_0/filtered_ready] [get_bd_pins filtered_ready]
    current_bd_instance $parent
}
