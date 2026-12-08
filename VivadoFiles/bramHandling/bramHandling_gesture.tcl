# One 256-slot circular buffer, PS access on A, PL writer on B.
create_bd_design bramHandling_gesture
current_bd_design bramHandling_gesture
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:bram_rtl:1.0 BRAM_PORTA
set_property -dict [list CONFIG.MASTER_TYPE BRAM_CTRL CONFIG.READ_WRITE_MODE READ_WRITE] [get_bd_intf_ports BRAM_PORTA]
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
create_bd_port -dir I -from 319 -to 0 sample_data
create_bd_port -dir I sample_valid
create_bd_port -dir I -from 31 -to 0 sample_fault

# Static inference read interface; arbitration stays with the memory.
foreach {name dir width} {read_addr I 32 read_request I 1 read_grant O 1 read_data O 32 commit_valid O 1 commit_count O 32 capture_fault O 1 result_bits I 32 result_sequence I 32 result_publish I 1 result_fault I 32} {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
}

create_bd_cell -type ip -vlnv xilinx.com:ip:blk_mem_gen:8.4 ring_mem
set_property -dict [list CONFIG.Memory_Type True_Dual_Port_RAM CONFIG.Operating_Mode_A READ_FIRST CONFIG.Operating_Mode_B READ_FIRST CONFIG.Assume_Synchronous_Clk true] [get_bd_cells ring_mem]
create_bd_cell -type module -reference bram_writer BramWriter
set_property -dict [list CONFIG.BUFFER_SAMPLES 256 CONFIG.WORDS_PER_SAMPLE 10 CONFIG.HEADER_BYTES 64] [get_bd_cells BramWriter]

create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 zero
set_property CONFIG.CONST_VAL 0 [get_bd_cells zero]
connect_bd_intf_net [get_bd_intf_ports BRAM_PORTA] [get_bd_intf_pins ring_mem/BRAM_PORTA]
connect_bd_net [get_bd_ports clk] [get_bd_pins BramWriter/clk] [get_bd_pins ring_mem/clkb]
connect_bd_net [get_bd_pins zero/dout] [get_bd_pins ring_mem/rstb]
foreach port {rst sample_data sample_valid sample_fault} {
    connect_bd_net [get_bd_ports $port] [get_bd_pins BramWriter/$port]
}
# Reuse the same writer in the unused BRAM region, with independent commit count.
create_bd_cell -type module -reference bram_writer ResultWriter
set_property -dict [list CONFIG.BUFFER_SAMPLES 256 CONFIG.WORDS_PER_SAMPLE 2 CONFIG.HEADER_BYTES 16 CONFIG.BASE_ADDR 10304] [get_bd_cells ResultWriter]
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconcat:1.0 ResultData
set_property CONFIG.NUM_PORTS 2 [get_bd_cells ResultData]
connect_bd_net [get_bd_ports result_sequence] [get_bd_pins ResultData/In0]
connect_bd_net [get_bd_ports result_bits] [get_bd_pins ResultData/In1]
connect_bd_net [get_bd_pins ResultData/dout] [get_bd_pins ResultWriter/sample_data]
connect_bd_net [get_bd_ports result_publish] [get_bd_pins ResultWriter/sample_valid]
connect_bd_net [get_bd_ports result_fault] [get_bd_pins ResultWriter/sample_fault]
connect_bd_net [get_bd_ports clk] [get_bd_pins ResultWriter/clk]
connect_bd_net [get_bd_ports rst] [get_bd_pins ResultWriter/rst]
create_bd_cell -type module -reference bram_arbiter BramArbiter
connect_bd_net [get_bd_pins BramArbiter/result_grant] [get_bd_pins ResultWriter/bram_grant]
foreach {from to} {bram_addr result_addr bram_din result_data bram_en result_en bram_we result_we} {
    connect_bd_net [get_bd_pins ResultWriter/$from] [get_bd_pins BramArbiter/$to]
}
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 one
set_property CONFIG.CONST_VAL 1 [get_bd_cells one]
connect_bd_net [get_bd_pins one/dout] [get_bd_pins BramWriter/bram_grant]
foreach {from to} {bram_addr writer_addr bram_din writer_data bram_en writer_en bram_we writer_we} {
    connect_bd_net [get_bd_pins BramWriter/$from] [get_bd_pins BramArbiter/$to]
}
foreach {from to} {bram_addr addrb bram_din dinb bram_en enb bram_we web} {
    connect_bd_net [get_bd_pins BramArbiter/$from] [get_bd_pins ring_mem/$to]
}
foreach port {read_addr read_request read_grant commit_valid commit_count capture_fault} {
    connect_bd_net [get_bd_ports $port] [get_bd_pins BramArbiter/$port]
}
connect_bd_net [get_bd_pins ring_mem/doutb] [get_bd_ports read_data]
regenerate_bd_layout
validate_bd_design
save_bd_design
