# Implement the gesture project (GeoCNN in impl_1, direct CNN and SNN in its child runs) and export the full bitstream,
# the XSA and the three partial bitstreams geo/direct/snn.bin of the reconfigurable partition.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file join $root Vivado GestureIntegration]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {set out [file normalize $::env(INTEGRATION_BUILD_DIR)]}
open_project [file join $out VivadoIntegration.xpr]
set jobs 4
if {[info exists ::env(IMU_JOBS)]} {set jobs $::env(IMU_JOBS)}
set_param general.maxThreads $jobs
foreach {run name} {impl_1 geo impl_direct direct impl_snn snn} {
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {
        launch_runs $run -to_step write_bitstream -jobs $jobs
        wait_on_run $run
    }
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {error "Implementation failed: $run"}
    open_run $run -name $run
    if {$run eq "impl_1"} {
        report_timing_summary -file [file join $out timing.rpt]
        report_utilization -file [file join $out utilization.rpt]
        report_drc -file [file join $out drc.rpt]
    }
    set setup [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    set hold [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
    puts "$run WNS=$setup WHS=$hold"
    if {$setup < 0 || $hold < 0} {error "Timing not met in $run; do not program the board"}
    write_bitstream -force -cell GestureIntegration_i/NeuralNetwork_0 [file join $out $name.bit] -bin_file
    if {$run eq "impl_1"} {write_hw_platform -fixed -include_bit -force -file [file join $out GestureIntegration.xsa]}
    close_design
}
close_project
