# Build an HLS core from the tracked sources into a shared IP repository.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file normalize $::env(IMU_BUILD_DIR)]
set core $::env(IMU_HLS_CORE)
if {$core ni {imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn}} {error "Unknown HLS core: $core"}
set src [file join $root VitisFiles hls $core]
file mkdir [file join $out hls $core]
file mkdir [file join $out ip]
cd [file join $out hls $core]
open_project -reset $core
set_top $core
add_files [file join $src $core.cpp]
# C simulation of the cores with a testbench: it replays test_data/<prefix>_in.txt against <prefix>_expected.txt.
# Further sources are compiled with the testbench: geometry_cnn is tested behind geometry_features.
set testbench {imu_compensate {tb_imu_compensate.cpp imu_comp} geometry_features {tb_geometry_features.cpp features}
               geometry_cnn {tb_geometry_cnn.cpp geometry ../geometry_features/geometry_features.cpp}}
set simulate 0
if {[dict exists $testbench $core]} {
    lassign [dict get $testbench $core] test_source prefix test_extra
    set test_input [file join $src test_data ${prefix}_in.txt]
    set test_expected [file join $src test_data ${prefix}_expected.txt]
    set simulate [expr {[file isfile $test_input] && [file isfile $test_expected]}]
}
if {$simulate} {
    add_files -tb [file join $src $test_source]
    foreach extra $test_extra {add_files -tb [file join $src $extra]}
}
open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 8 -name default
config_rtl -reset state -reset_level high
if {$simulate} {
    csim_design -argv "\"$test_input\" \"$test_expected\""
}
csynth_design
export_design -format ip_catalog -output [file join $out ip $core.zip]
set dest [file join $out ip $core]
file delete -force $dest
file copy [file join $core solution1 impl ip] $dest
if {![file exists [file join $dest component.xml]]} {error "HLS IP export missing: $core"}
exit
