# Separate static integration project. Original Vivado/ and source BDs are unchanged.
set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set src [file join $root VivadoFiles]
set project [file join $root Vivado GestureIntegration]
set out $project
set build [lindex $argv 0]
set release [version -short]
if {[file exists [file join $project VivadoIntegration.xpr]]} {error "Integration project already exists: $project"}
create_project VivadoIntegration $project -part xc7z020clg400-1
set_property target_language VHDL [current_project]
set_property PR_FLOW 1 [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY XPM_FIFO} [current_project]
set_property ip_repo_paths [list [file join $root Vivado ip]] [current_project]
update_ip_catalog
foreach core {imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn} {
    if {![llength [get_ipdefs -all xilinx.com:hls:$core:1.0]]} {error "Missing HLS IP: $core"}
}
foreach f {IMU_Data_fetcher/CTRL.vhd IMU_Data_fetcher/addrSM.vhd IMU_Data_fetcher/clock_div.vhd DataHandler/imu_sample_cdc.vhd} {add_files -norecurse [file join $src $f]}
foreach f {DataHandler/filter_sync.vhd DataHandler/Decimation.vhd bramHandling/bram_writer.vhd bramHandling/bram_arbiter.vhd DataHandler/Normalization.vhd Inference/inference_scheduler.vhd Inference/network_runner.vhd NeuralNetwork/nn_interface.vhd DFX/dfx_control.vhd DFX/nn_isolation.vhd} {add_files -norecurse [file join $src $f]}
# The two unused mode switches have no function in the parallel acquisition design.
set fd [open [file join $src "PYNQ-Z2 v1.0.xdc"] r]
set constraints [read $fd]
close $fd
regsub -all -line {^set_property[^\n]*get_ports[^\n]*sel\[[01]\][^\n]*$} $constraints {} constraints
set xdc [file join $out integration.xdc]
set fd [open $xdc w]; puts $fd $constraints; close $fd
add_files -fileset constrs_1 -norecurse $xdc
set floorplan [file join $src NeuralNetwork floorplan.xdc]
add_files -fileset constrs_1 -norecurse $floorplan
set_property USED_IN_SYNTHESIS false [get_files $floorplan]

update_compile_order -fileset sources_1

set fd [open [file join $src IMU_Data_fetcher IMU_Data_fetcher.tcl] r]
set script [read $fd]; close $fd
regsub -line {^set scripts_vivado_version [0-9]+\.[0-9]+} $script "set scripts_vivado_version $release" script
eval $script
current_bd_design IMU_Data_fetcher
validate_bd_design; save_bd_design

foreach f {DataHandler/DataHandler_parallel.tcl bramHandling/bramHandling_gesture.tcl ps_side/ps_side_gesture.tcl Inference/Inference.tcl NeuralNetwork/GeoCNN.tcl DFX/DFX.tcl GestureIntegration/GestureIntegration.tcl} {
    source [file join $src $f]
}
set top [get_files -quiet */GestureIntegration.bd]
add_files -norecurse [make_wrapper -files $top -top]
set_property top GestureIntegration_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $top
# Initial DFX configuration. Additional RMs will share this partition.
create_pr_configuration -name config_0 -partitions [list GestureIntegration_i/NeuralNetwork_0:GeoCNN_inst_0]
set_property PR_CONFIGURATION config_0 [get_runs impl_1]
set_property STRATEGY Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
puts "Integration project: $project/VivadoIntegration.xpr"
close_project
if {$build eq "1"} {
    source [file join $here build_integration_hardware.tcl]
}
