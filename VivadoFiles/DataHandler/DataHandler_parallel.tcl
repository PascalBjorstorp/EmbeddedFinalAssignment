# Parallel compensated Raw/FIR/IIR pipeline, shared sample index and decimation.
create_bd_design DataHandler_parallel
current_bd_design DataHandler_parallel
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type clk fetch_clk
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
create_bd_port -dir I -from 95 -to 0 data_in
create_bd_port -dir I activate
create_bd_port -dir O -from 319 -to 0 sample_data
create_bd_port -dir O sample_valid
create_bd_port -dir O -from 31 -to 0 sample_fault
create_bd_port -dir O -type rst sample_reset
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports sample_reset]

create_bd_cell -type module -reference sample_cdc SampleCDC
create_bd_cell -type ip -vlnv xilinx.com:hls:imu_compensate:1.0 Compensation
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 CompStart
set_property -dict [list CONFIG.CONST_WIDTH 1 CONFIG.CONST_VAL 1] [get_bd_cells CompStart]
connect_bd_net [get_bd_pins CompStart/dout] [get_bd_pins Compensation/ap_start]
create_bd_cell -type ip -vlnv xilinx.com:hls:FIR_lowpass:1.0 FIR
create_bd_cell -type ip -vlnv xilinx.com:hls:IIR_lowpass:1.0 IIR
create_bd_cell -type module -reference filter_sync FilterSync
create_bd_cell -type module -reference decimator Decimation
set_property -dict [list CONFIG.FACTOR 16 CONFIG.DATA_WIDTH 320] [get_bd_cells Decimation]

connect_bd_net [get_bd_ports clk] [get_bd_pins SampleCDC/clk] [get_bd_pins Compensation/ap_clk] [get_bd_pins FIR/ap_clk] [get_bd_pins IIR/ap_clk] [get_bd_pins FilterSync/clk] [get_bd_pins Decimation/clk]
foreach {port pin} {rst rst fetch_clk fetch_clk data_in data_in activate activate} {
    connect_bd_net [get_bd_ports $port] [get_bd_pins SampleCDC/$pin]
}
connect_bd_net [get_bd_pins SampleCDC/rst_out] [get_bd_pins Compensation/ap_rst] [get_bd_pins FIR/ap_rst] [get_bd_pins IIR/ap_rst] [get_bd_pins FilterSync/rst] [get_bd_pins Decimation/rst] [get_bd_ports sample_reset]
connect_bd_net [get_bd_pins SampleCDC/data_out] [get_bd_pins Compensation/data_in]
connect_bd_net [get_bd_pins SampleCDC/data_ready] [get_bd_pins Compensation/data_in_ap_vld] [get_bd_pins FilterSync/sample_accepted]
connect_bd_net [get_bd_pins Compensation/ap_done] [get_bd_pins FilterSync/comp_done]
connect_bd_net [get_bd_pins FilterSync/input_ready] [get_bd_pins SampleCDC/consume]
connect_bd_net [get_bd_pins SampleCDC/overflow] [get_bd_pins FilterSync/fifo_overflow]
connect_bd_net [get_bd_pins Compensation/data_out] [get_bd_pins FIR/data_in] [get_bd_pins IIR/data_in] [get_bd_pins FilterSync/raw_data]
connect_bd_net [get_bd_pins Compensation/data_out_ap_vld] [get_bd_pins FIR/activate] [get_bd_pins IIR/activate] [get_bd_pins FilterSync/raw_valid]
foreach {filter port} {FIR fir IIR iir} {
    connect_bd_net [get_bd_pins $filter/data_out] [get_bd_pins FilterSync/${port}_data]
    connect_bd_net [get_bd_pins $filter/data_ready] [get_bd_pins FilterSync/${port}_valid]
}
connect_bd_net [get_bd_pins FilterSync/data_out] [get_bd_pins Decimation/data_in]
connect_bd_net [get_bd_pins FilterSync/data_ready] [get_bd_pins Decimation/activate]

connect_bd_net [get_bd_pins FilterSync/fault] [get_bd_ports sample_fault]
connect_bd_net [get_bd_pins Decimation/data_out] [get_bd_ports sample_data]
connect_bd_net [get_bd_pins Decimation/data_ready] [get_bd_ports sample_valid]
regenerate_bd_layout
validate_bd_design
save_bd_design
