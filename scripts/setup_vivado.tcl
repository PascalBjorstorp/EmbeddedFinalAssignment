# Build the current block design hierarchy in the repository's Vivado folder.
set root [file dirname [file dirname [file normalize [info script]]]]
set src [file join $root VivadoFiles]
set out [file normalize [lindex $argv 0]]
set build [lindex $argv 1]
set project [file join $root Vivado IMU_data_transmitter]
set release [version -short]
set_param general.maxThreads 2
if {$release ni {2025.2 2026.1}} {error "Use Vivado 2025.2 or 2026.1"}
if {[file exists [file join $project Vivado.xpr]]} {error "Move the existing Vivado project to a backup before rebuilding"}
create_project Vivado $project -part xc7z020clg400-1
set_property target_language VHDL [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY XPM_FIFO} [current_project]
set shared_ip [file join $root Vivado ip]
file mkdir $shared_ip
foreach core {imu_compensate FIR_lowpass IIR_lowpass} {
    set source_ip [file join $out ip $core]
    set target_ip [file join $shared_ip $core]
    if {![file exists $target_ip]} {file copy $source_ip $target_ip}
}
set_property ip_repo_paths [list $shared_ip] [current_project]
update_ip_catalog
foreach core {imu_compensate FIR_lowpass IIR_lowpass} {
    if {![llength [get_ipdefs -all xilinx.com:hls:$core:1.0]]} {error "Missing HLS IP: $core"}
}
foreach f {IMU_Data_fetcher/CTRL.vhd IMU_Data_fetcher/addrSM.vhd IMU_Data_fetcher/clock_div.vhd bramHandling/bram_writer.vhd DataHandler/imu_sample_cdc.vhd DataHandler/MUX_3_to_1.vhd DataHandler/Decimation.vhd DataHandler/Normalization.vhd Inference/window.vhd} {
    add_files -norecurse [file join $src $f]
}
add_files -fileset constrs_1 -norecurse [glob -directory $src *.xdc]
update_compile_order -fileset sources_1

foreach design {IMU_Data_fetcher DataHandler bramHandling ps_side IMU_data_transmitter} {
    set path [file join $src $design.tcl]
    if {$design ne "IMU_data_transmitter"} {set path [file join $src $design $design.tcl]}
    set fd [open $path r]
    set script [read $fd]
    close $fd
    regsub -line {^set scripts_vivado_version [0-9]+\.[0-9]+} $script "set scripts_vivado_version $release" script
    eval $script
    set bd [get_files -quiet */$design.bd]
    if {[llength $bd] != 1} {error "Failed to create $design"}
    current_bd_design $design
    validate_bd_design
    save_bd_design
}
set top [get_files -quiet */IMU_data_transmitter.bd]
add_files -norecurse [make_wrapper -files $top -top]
set_property top IMU_data_transmitter_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $top
set tb [file join $src sim tb_datahandler.vhd]
if {[file exists $tb]} {
    add_files -fileset sim_1 -norecurse $tb
    set_property FILE_TYPE {VHDL 2008} [get_files $tb]
    set_property top tb_datahandler [get_filesets sim_1]
}
if {$build eq "1"} {
    launch_runs impl_1 -to_step write_bitstream -jobs $::env(IMU_JOBS)
    wait_on_run impl_1
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs impl_1]]]} {
        error "Implementation did not complete; inspect Vivado/IMU_data_transmitter/Vivado.runs"
    }
    open_run impl_1
    report_timing_summary -file [file join $out timing.rpt]
    report_utilization -file [file join $out utilization.rpt]
    write_hw_platform -fixed -include_bit -force -file [file join $out IMU_data_transmitter_wrapper.xsa]
}
puts "Vivado project: $project/Vivado.xpr"
close_project
