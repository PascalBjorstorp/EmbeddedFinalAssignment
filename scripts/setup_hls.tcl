# Build the three HLS cores from the tracked sources into a shared IP repository.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file normalize $::env(IMU_BUILD_DIR)]
set core $::env(IMU_HLS_CORE)
if {$core ni {imu_compensate FIR_lowpass IIR_lowpass}} {error "Unknown HLS core: $core"}
set src [file join $root VitisFiles hls $core]
file mkdir [file join $out hls $core]
file mkdir [file join $out ip]
cd [file join $out hls $core]
open_project -reset $core
set_top $core
add_files [file join $src $core.cpp]
if {$core eq "imu_compensate"} {
    add_files -tb [file join $src tb_imu_compensate.cpp]
}
open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 8 -name default
config_rtl -reset state -reset_level high
if {$core eq "imu_compensate"} {
    csim_design -argv "\"[file join $src test_data imu_comp_in.txt]\" \"[file join $src test_data imu_comp_expected.txt]\""
}
csynth_design
export_design -format ip_catalog -output [file join $out ip $core.zip]
set dest [file join $out ip $core]
file delete -force $dest
file copy [file join $core solution1 impl ip] $dest
if {![file exists [file join $dest component.xml]]} {error "HLS IP export missing: $core"}
exit
