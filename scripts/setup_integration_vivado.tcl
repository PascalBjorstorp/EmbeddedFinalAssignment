# Create the gesture project from tracked RTL and exported HLS IP.
set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set src [file join $root VivadoFiles]
set project [file join $root Vivado GestureIntegration_v2]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {
    set project [file normalize $::env(INTEGRATION_BUILD_DIR)]
}
set out $project
set ip_dir [file join $root Vivado HLS_v2 ip]
if {[info exists ::env(INTEGRATION_IP_DIR)]} {
    set ip_dir [file normalize $::env(INTEGRATION_IP_DIR)]
}
file mkdir $out
set build [lindex $argv 0]
if {[file exists [file join $project VivadoIntegration.xpr]]} {error "Integration project already exists: $project"}
create_project VivadoIntegration $project -part xc7z020clg400-1
set_property target_language VHDL [current_project]
set_property PR_FLOW 1 [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY XPM_FIFO} [current_project]
set_property ip_repo_paths [list $ip_dir] [current_project]
update_ip_catalog
foreach core {imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn direct_cnn SNNClassify} {
    if {![llength [get_ipdefs -all xilinx.com:hls:$core:1.0]]} {error "Missing HLS IP: $core"}
}
foreach f {IMU_Data_fetcher/CTRL.vhd IMU_Data_fetcher/addrSM.vhd IMU_Data_fetcher/clock_div.vhd DataHandler/imu_sample_cdc.vhd} {add_files -norecurse [file join $src $f]}
foreach f {DataHandler/filter_sync.vhd DataHandler/Decimation.vhd bramHandling/bram_writer.vhd bramHandling/bram_arbiter.vhd DataHandler/Normalization.vhd Inference/window.vhd Inference/inference_scheduler.vhd Inference/network_runner.vhd DFX/dfx_control.vhd NeuralNetwork/snn_class_index.vhd} {add_files -norecurse [file join $src $f]}
# The two unused mode switches and the LEDs (the last SPI byte) have no function in the parallel acquisition design.
set fd [open [file join $src "PYNQ-Z2 v1.0.xdc"] r]
set constraints [read $fd]
close $fd
regsub -all -line {^set_property[^\n]*get_ports[^\n]*(sel\[[01]\]|led\[[0-7]\])[^\n]*$} $constraints {} constraints
set xdc [file join $out integration.xdc]
set fd [open $xdc w]; puts $fd $constraints; close $fd
add_files -fileset constrs_1 -norecurse $xdc
set floorplan [file join $src NeuralNetwork floorplan.xdc]
add_files -fileset constrs_1 -norecurse $floorplan
set_property USED_IN_SYNTHESIS false [get_files $floorplan]

update_compile_order -fileset sources_1

source [file join $src IMU_Data_fetcher IMU_Data_fetcher.tcl]

foreach f {
    DataHandler/DataHandler_parallel.tcl
    bramHandling/bramHandling_gesture.tcl
    ps_side/ps_side_gesture.tcl
    Inference/Inference.tcl
    DFX/DFX.tcl
    NeuralNetwork/GeoCNN.tcl
    NeuralNetwork/Direct_CNN.tcl
    NeuralNetwork/SNN.tcl
    GestureIntegration/GestureIntegration.tcl
} {
    source [file join $src $f]
}
set top [get_files -quiet */GestureIntegration.bd]
add_files -norecurse [make_wrapper -files $top -top]
set_property top GestureIntegration_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $top
create_ip_run $top
set parent [get_runs impl_1]
set strategy Performance_ExplorePostRoutePhysOpt
set_property STRATEGY $strategy $parent
set partition GestureIntegration_i/NeuralNetwork_0
foreach {module configuration run} {
    GeoCNN config_0 impl_1
    Direct_CNN config_direct impl_direct
    SNN config_snn impl_snn
} {
    set rm [get_reconfig_modules -quiet ${module}_inst_*]
    if {[llength $rm] != 1} {error "Expected one reconfigurable module for $module, found: $rm"}
    create_pr_configuration -name $configuration -partitions [list $partition:$rm]
    if {$run eq "impl_1"} {
        set_property PR_CONFIGURATION $configuration $parent
    } else {
        create_run $run -parent_run $parent -flow [get_property FLOW $parent] \
            -constrset [get_property CONSTRSET $parent] -strategy $strategy -pr_config $configuration
    }
    set_property -dict [list {STEPS.ROUTE_DESIGN.ARGS.MORE OPTIONS} -tns_cleanup] [get_runs $run]
}
current_run -implementation $parent
puts "Integration project: $project/VivadoIntegration.xpr"
close_project
if {$build eq "1"} {
    source [file join $here build_integration_hardware.tcl]
}
