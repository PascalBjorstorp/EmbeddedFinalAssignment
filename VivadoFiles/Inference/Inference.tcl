# Static inference FSM. No network/filter identity enters the RM data interface.
create_bd_design Inference
current_bd_design Inference
create_bd_port -dir I -type clk clk
set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
set io {
    commit_valid I 1 commit_count I 32 capture_fault I 1
    sample_data I 320 sample_valid I 1
    cfg_ready I 1 cfg_request O 1 cfg_target O 2 cfg_done I 1 cfg_error I 1
    nn_start O 1 nn_data O 96 nn_valid O 1 nn_ready I 1 nn_idle I 1 nn_result_valid I 1 nn_class I 3
    result_bits O 32 result_sequence O 32 result_publish O 1 result_fault O 32
}
create_bd_cell -type module -reference inference_scheduler Scheduler
# Only GeoCNN is integrated; exercise real DFX reloads. Every window is then read by one network per frame, else by three.
set geo_test true
set_property CONFIG.GEO_TEST $geo_test [get_bd_cells Scheduler]
create_bd_cell -type module -reference network_runner Runner
set_property CONFIG.NETWORKS [expr {$geo_test ? 1 : 3}] [get_bd_cells Runner]
set runner_ports {sample_data sample_valid nn_start nn_data nn_valid nn_ready nn_idle nn_result_valid nn_class}
foreach {name dir width} $io {
    if {$width == 1} {create_bd_port -dir $dir $name} else {create_bd_port -dir $dir -from [expr {$width-1}] -to 0 $name}
    set cell [expr {$name in $runner_ports ? "Runner" : "Scheduler"}]
    connect_bd_net [get_bd_ports $name] [get_bd_pins $cell/$name]
}
foreach name {clk rst} {
    connect_bd_net [get_bd_ports $name] [get_bd_pins Scheduler/$name] [get_bd_pins Runner/$name]
}
foreach name {window_rst window_ready window_overflow run_start run_abort run_normalize run_idle run_done run_fault run_classes} {
    connect_bd_net [get_bd_pins Scheduler/$name] [get_bd_pins Runner/$name]
}
regenerate_bd_layout
validate_bd_design
save_bd_design
