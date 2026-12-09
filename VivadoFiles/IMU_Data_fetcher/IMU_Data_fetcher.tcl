# SPI fetcher: the divider, byte transaction controller and address sequencer.
create_bd_design IMU_Data_fetcher
current_bd_design IMU_Data_fetcher
create_bd_port -dir I -type clk sysclk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports sysclk]
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
foreach name {MISO en} {create_bd_port -dir I $name}
foreach name {MOSI SCLK CS dataReady} {create_bd_port -dir O $name}
create_bd_port -dir O -from 7 -to 0 led
create_bd_port -dir O -from 95 -to 0 dataOUT
create_bd_port -dir O -type clk clk_out
set_property CONFIG.FREQ_HZ 5208333 [get_bd_ports clk_out]

foreach name {CTRL addrSM clock_div} {
    create_bd_cell -type module -reference $name ${name}_0
}
set_property -dict [list CONFIG.DESIRED_FREQ 5000000 CONFIG.MAIN_CLK_FREQ 125000000] [get_bd_cells clock_div_0]
set_property CONFIG.FREQ_HZ 5208333 [get_bd_pins clock_div_0/out_clk]
foreach {port pin} {MISO MISO en en MOSI MOSI SCLK SCLK CS cs} {
    connect_bd_net [get_bd_ports $port] [get_bd_pins CTRL_0/$pin]
}
foreach name {dataOUT dataReady} {
    connect_bd_net [get_bd_ports $name] [get_bd_pins addrSM_0/$name]
}
connect_bd_net [get_bd_pins CTRL_0/data1] [get_bd_ports led] [get_bd_pins addrSM_0/dataIN]
connect_bd_net [get_bd_pins CTRL_0/data_ready] [get_bd_pins addrSM_0/spiDataReady]
connect_bd_net [get_bd_pins addrSM_0/address] [get_bd_pins CTRL_0/addr1]
connect_bd_net [get_bd_pins clock_div_0/out_clk] [get_bd_ports clk_out] [get_bd_pins CTRL_0/clk] [get_bd_pins addrSM_0/clk]
connect_bd_net [get_bd_ports sysclk] [get_bd_pins clock_div_0/clk]
connect_bd_net [get_bd_ports rst] [get_bd_pins clock_div_0/rst] [get_bd_pins CTRL_0/rst] [get_bd_pins addrSM_0/rst]
regenerate_bd_layout
validate_bd_design
save_bd_design
