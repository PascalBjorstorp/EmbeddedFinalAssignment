# Recreate block designs in dependency order, then optionally build.
set root [file dirname [file dirname [file normalize [info script]]]]
set src [file join $root VivadoFiles]
set out [file normalize [lindex $argv 0]]
set build [lindex $argv 1]
if {[file exists [file join $out vivado]]} {error "Vivado output already exists: $out/vivado"}
set release [version -short]
if {$release ni {2025.2 2026.1}} {error "Use Vivado 2025.2 or 2026.1 for this design"}

create_project IMU [file join $out vivado] -part xc7z020clg400-1
set_property target_language VHDL [current_project]
# The exported PS configuration and XDC contain the board settings explicitly.
# The optional board catalog is not required for project reconstruction.
add_files -norecurse [glob -directory $src *.vhd]
add_files -fileset constrs_1 -norecurse [glob -directory $src *.xdc]
update_compile_order -fileset sources_1

foreach design {IMU_Data_fetcher DataHandler IMU_data_transmitter} {
    # For 2026.1, adapt only the exported version guard in memory.
    # The export still checks all required IPs/modules and validates the design.
    set path [file join $src ${design}.tcl]
    if {$release eq "2025.2" || $design eq "DataHandler"} {
        source $path
    } else {
        set fd [open $path r]
        set script [read $fd]
        close $fd
        if {![regsub -line {^set scripts_vivado_version [0-9]+\.[0-9]+} $script "set scripts_vivado_version $release" script]} {
            error "Missing version guard in $path"
        }
        eval $script
    }
    set bd [get_files -quiet */${design}.bd]
    if {[llength $bd] != 1} {error "Failed to create $design"}
    current_bd_design $design
    validate_bd_design
    save_bd_design
}
current_bd_design IMU_data_transmitter
attach_datahandler
set top [get_files -quiet */IMU_data_transmitter.bd]
add_files -norecurse [make_wrapper -files $top -top]
set_property top IMU_data_transmitter_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $top

if {$build eq "1"} {
    launch_runs impl_1 -to_step write_bitstream -jobs $::env(IMU_JOBS)
    wait_on_run impl_1
    if {![string match "*write_bitstream Complete*" [get_property STATUS [get_runs impl_1]]]} {
        error "Implementation did not complete; inspect vivado/IMU.runs"
    }
    open_run impl_1
    write_hw_platform -fixed -include_bit -force -file [file join $out IMU_data_transmitter_wrapper.xsa]
}
puts "Vivado project: $out/vivado/IMU.xpr"
close_project
