# Implement the gesture project and export its matching full/partial hardware.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file join $root Vivado GestureIntegration]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {set out [file normalize $::env(INTEGRATION_BUILD_DIR)]}
open_project [file join $out VivadoIntegration.xpr]
set jobs 4
if {[info exists ::env(IMU_JOBS)]} {set jobs $::env(IMU_JOBS)}
set_param general.maxThreads $jobs
if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs impl_1]]]} {
    launch_runs impl_1 -to_step write_bitstream -jobs $jobs
    wait_on_run impl_1
}
if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs impl_1]]]} {error "Implementation failed"}
open_run impl_1
report_timing_summary -file [file join $out timing.rpt]
report_utilization -file [file join $out utilization.rpt]
report_drc -file [file join $out drc.rpt]
set setup [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set hold [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "WNS=$setup WHS=$hold"
if {$setup < 0 || $hold < 0} {error "Timing not met; do not program the board"}
write_bitstream -force -cell GestureIntegration_i/NeuralNetwork_0 [file join $out geo.bit] -bin_file
write_hw_platform -fixed -include_bit -force -file [file join $out GestureIntegration.xsa]
close_project
