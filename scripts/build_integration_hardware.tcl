# Implement the gesture project (GeoCNN in impl_1, direct CNN and SNN in its child runs) and export the full bitstream,
# the XSA and the three partial bitstreams geo/direct/snn.bin of the reconfigurable partition.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file join $root Vivado GestureIntegration]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {set out [file normalize $::env(INTEGRATION_BUILD_DIR)]}
open_project [file join $out VivadoIntegration.xpr]
set jobs 2
if {[info exists ::env(IMU_JOBS)]} {set jobs $::env(IMU_JOBS)}
set_param general.maxThreads $jobs
# Validate every implementation before publishing any firmware artifacts.
foreach {run name} {impl_1 geo impl_direct direct impl_snn snn} {
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {
        launch_runs $run -to_step write_bitstream -jobs $jobs
        wait_on_run $run
    }
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {error "Implementation failed: $run"}
    open_run $run -name $run
    set report_name [expr {$name eq "geo" ? "timing" : "timing_$name"}]
    report_timing_summary -file [file join $out $report_name.rpt]
    report_utilization -file [file join $out utilization_$name.rpt]
    if {$run eq "impl_1"} {
        report_drc -file [file join $out drc.rpt]
    }
    set setup [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    set hold [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
    puts "$run WNS=$setup WHS=$hold"
    if {$setup < 0 || $hold < 0} {error "Timing not met in $run; do not program the board"}
    close_design
}
# Explicitly verify that the static implementation is compatible across RMs.
set runs_dir [file join $out VivadoIntegration.runs]
set routed GestureIntegration_wrapper_postroute_physopt.dcp
if {![file isfile [file join $runs_dir impl_1 $routed]]} {set routed GestureIntegration_wrapper_routed.dcp}
pr_verify -full_check [file join $runs_dir impl_1 $routed] [file join $runs_dir impl_direct $routed]
pr_verify -full_check [file join $runs_dir impl_1 $routed] [file join $runs_dir impl_snn $routed]
foreach {run name} {impl_1 geo impl_direct direct impl_snn snn} {
    open_run $run -name $run
    write_bitstream -force -cell GestureIntegration_i/NeuralNetwork_0 [file join $out $name.bit] -bin_file
    close_design
}
open_run impl_1
write_hw_platform -fixed -include_bit -force -file [file join $out GestureIntegration.xsa]
close_project
