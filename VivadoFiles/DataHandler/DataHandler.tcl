# CDC, HLS compensation and filtering, and the separate NN preprocessing path.
create_bd_design DataHandler
current_bd_design DataHandler
foreach {name rate} {fetch_clk 5208333 clk 125000000} {
    create_bd_port -dir I -type clk $name
    set_property CONFIG.FREQ_HZ $rate [get_bd_ports $name]
}
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
create_bd_port -dir I -from 95 -to 0 data_in
create_bd_port -dir I activate
create_bd_port -dir I -from 1 -to 0 sel
create_bd_port -dir O -from 95 -to 0 data_out
create_bd_port -dir O data_ready
create_bd_port -dir O -from 95 -to 0 nn_data
create_bd_port -dir O nn_valid

create_bd_cell -type module -reference sample_cdc SampleCDC
create_bd_cell -type ip -vlnv xilinx.com:hls:imu_compensate:1.0 Compensation
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 CompStart
set_property -dict [list CONFIG.CONST_WIDTH 1 CONFIG.CONST_VAL 1] [get_bd_cells CompStart]
connect_bd_net [get_bd_pins CompStart/dout] [get_bd_pins Compensation/ap_start] [get_bd_pins SampleCDC/consume]
source [file join $src DataHandler filterSelector.tcl]
create_filter_selector FilterSelector
create_bd_cell -type module -reference decimator Decimation
create_bd_cell -type module -reference normalizer Normalization

connect_bd_net [get_bd_ports fetch_clk] [get_bd_pins SampleCDC/fetch_clk]
connect_bd_net [get_bd_ports clk] [get_bd_pins SampleCDC/clk] [get_bd_pins Compensation/ap_clk] [get_bd_pins FilterSelector/clk] [get_bd_pins Decimation/clk] [get_bd_pins Normalization/clk]
connect_bd_net [get_bd_ports rst] [get_bd_pins SampleCDC/rst]
connect_bd_net [get_bd_ports data_in] [get_bd_pins SampleCDC/data_in]
connect_bd_net [get_bd_ports activate] [get_bd_pins SampleCDC/activate]
connect_bd_net [get_bd_pins SampleCDC/data_out] [get_bd_pins Compensation/data_in] [get_bd_pins FilterSelector/raw_data]
connect_bd_net [get_bd_pins SampleCDC/data_ready] [get_bd_pins Compensation/data_in_ap_vld] [get_bd_pins FilterSelector/raw_valid]
connect_bd_net [get_bd_pins SampleCDC/rst_out] [get_bd_pins Compensation/ap_rst] [get_bd_pins FilterSelector/rst] [get_bd_pins Decimation/rst] [get_bd_pins Normalization/rst]
connect_bd_net [get_bd_pins Compensation/data_out] [get_bd_pins FilterSelector/data_in]
connect_bd_net [get_bd_pins Compensation/data_out_ap_vld] [get_bd_pins FilterSelector/activate]
connect_bd_net [get_bd_ports sel] [get_bd_pins FilterSelector/sel]
connect_bd_net [get_bd_pins FilterSelector/data_out] [get_bd_ports data_out] [get_bd_pins Decimation/data_in]
connect_bd_net [get_bd_pins FilterSelector/data_ready] [get_bd_ports data_ready]
connect_bd_net [get_bd_pins FilterSelector/filtered_ready] [get_bd_pins Decimation/activate]
connect_bd_net [get_bd_pins Decimation/data_out] [get_bd_pins Normalization/data_in]
connect_bd_net [get_bd_pins Decimation/data_ready] [get_bd_pins Normalization/activate]
connect_bd_net [get_bd_pins Normalization/data_out] [get_bd_ports nn_data]
connect_bd_net [get_bd_pins Normalization/data_ready] [get_bd_ports nn_valid]
regenerate_bd_layout
validate_bd_design
save_bd_design
