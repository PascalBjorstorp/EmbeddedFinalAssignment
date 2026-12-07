# Source this script with the Vivado project open to add the test block design.
set design_name IMU_Data_fetcher_rate_test
set existing_design [get_files -quiet */${design_name}.bd]
if {[llength $existing_design] != 0} {
    open_bd_design [lindex $existing_design 0]
    return
}

set controller_file [file join [file dirname [file normalize [info script]]] CTRL_rate_test.vhd]
if {[llength [get_files -quiet $controller_file]] == 0} {
    add_files -norecurse $controller_file
}
update_compile_order -fileset sources_1

create_bd_design $design_name
create_bd_cell -type module -reference CTRL_rate_test CTRL_rate_test_0

create_bd_port -dir I -type clk -freq_hz 125000000 sysclk
create_bd_port -dir O -type clk -freq_hz 125000000 clk_out
connect_bd_net [get_bd_ports sysclk] [get_bd_ports clk_out] [get_bd_pins CTRL_rate_test_0/clk]

create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
connect_bd_net [get_bd_ports rst] [get_bd_pins CTRL_rate_test_0/rst]

foreach port {en MISO} {
    create_bd_port -dir I $port
    connect_bd_net [get_bd_ports $port] [get_bd_pins CTRL_rate_test_0/$port]
}

foreach port {MOSI SCLK CS dataReady config_busy} {
    create_bd_port -dir O $port
    connect_bd_net [get_bd_ports $port] [get_bd_pins CTRL_rate_test_0/$port]
}

foreach {port upper_bit} {
    dataOUT 95
    led 7
    sample_index 31
    active_odr_hz 15
    active_mode 1
    active_preset 2
} {
    create_bd_port -dir O -from $upper_bit -to 0 $port
    connect_bd_net [get_bd_ports $port] [get_bd_pins CTRL_rate_test_0/$port]
}

validate_bd_design
save_bd_design
