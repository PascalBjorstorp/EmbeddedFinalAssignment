# Implement the gesture project and export its matching full/partial hardware.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file join $root Vivado GestureIntegration_v2]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {set out [file normalize $::env(INTEGRATION_BUILD_DIR)]}
open_project [file join $out VivadoIntegration.xpr]
set jobs 4
if {[info exists ::env(IMU_JOBS)]} {set jobs $::env(IMU_JOBS)}
set_param general.maxThreads $jobs

open_bd_design [get_files */Inference.bd]
set geo_only [get_property CONFIG.GEO_TEST [get_bd_cells Scheduler]]
close_bd_design [current_bd_design]
set models {geo impl_1}
if {!$geo_only} {
    lappend models direct impl_direct snn impl_snn
}
foreach {model run} $models {
    if {[llength [get_runs -quiet $run]] != 1} {
        error "Missing the $model DFX implementation run ($run)."
    }
}

# Verify all requested configurations before exporting firmware inputs.
foreach {model run} $models {
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {
        launch_runs $run -to_step write_bitstream -jobs $jobs
        wait_on_run $run
    }
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs $run]]]} {
        error "Implementation failed for $model ($run)."
    }
    open_run $run
    set report_name [expr {$model eq "geo" ? "timing" : "timing_$model"}]
    report_timing_summary -file [file join $out $report_name.rpt]
    if {$model eq "geo"} {
        report_utilization -file [file join $out utilization.rpt]
        report_drc -file [file join $out drc.rpt]
    }
    set setup [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    set hold [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
    puts "$model WNS=$setup WHS=$hold"
    if {$setup < 0 || $hold < 0} {error "Timing is not met for $model ($run)."}
    close_design
}

foreach {model run} $models {
    open_run $run
    write_bitstream -force -cell GestureIntegration_i/NeuralNetwork_0 [file join $out $model.bit] -bin_file
    close_design
}
open_run impl_1
write_hw_platform -fixed -include_bit -force -file [file join $out GestureIntegration.xsa]
close_project
