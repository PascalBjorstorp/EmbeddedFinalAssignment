# Build one HLS core ($IMU_HLS_CORE): C simulation against its vectors, synthesis, IP export to $IMU_BUILD_DIR/ip.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file normalize $::env(IMU_BUILD_DIR)]
set core $::env(IMU_HLS_CORE)
if {$core eq "SNNClassify"} {set core SNN}
# core -> source folder, input and expected C-sim vectors, testbench files, compiler flags (no vectors: no C-sim)
set cores {
    imu_compensate    {imu_compensate test_data/imu_comp_in.txt test_data/imu_comp_expected.txt tb_imu_compensate.cpp {}}
    FIR_lowpass       {FIR_lowpass test_data/fir_in.txt test_data/fir_expected.txt ../tb_lowpass.cpp -DFILTER=FIR_lowpass}
    IIR_lowpass       {IIR_lowpass test_data/iir_in.txt test_data/iir_expected.txt ../tb_lowpass.cpp -DFILTER=IIR_lowpass}
    geometry_features {geometry_features test_data/features_in.txt test_data/features_expected.txt tb_geometry_features.cpp {}}
    geometry_cnn      {geometry_cnn test_data/geometry_in.txt test_data/geometry_expected.txt
                       {tb_geometry_cnn.cpp ../geometry_features/geometry_features.cpp} {}}
    temporal_cnn      {temporal_cnn test_data/temporal_in.txt test_data/temporal_expected.txt ../tb_window_cnn.cpp -DTOP=temporal_cnn}
    direct_cnn        {CNN_direct model/validation_input_q12.txt model/validation_expected_fixed.txt ../tb_window_cnn.cpp {-Imodel -DTOP=direct_cnn}}
    SNN               {SNN {} {} {} {}}
}
if {![dict exists $cores $core]} {error "Unknown HLS core: $core"}
lassign [dict get $cores $core] folder input expected testbench flags
set src [file join $root VitisFiles hls $folder]
set flags [string map [list -Imodel -I[file join $src model]] $flags]
set vectors {}
if {$input ne ""} {set vectors [list [file join $src $input] [file join $src $expected]]}
foreach f $vectors {if {![file isfile $f]} {error "Missing regression vectors: $f"}}
# The core's own Vitis component settings: top function, source file, clock uncertainty.
set fd [open [file join $src hls_config.cfg]]; set cfg [read $fd]; close $fd
foreach {key var} {syn.top top syn.file source clock_uncertainty uncertainty} {
    if {![regexp -line "^$key=(.*)$" $cfg -> $var]} {error "$key missing in [file join $src hls_config.cfg]"}
}

file mkdir [file join $out hls $core] [file join $out ip]
cd [file join $out hls $core]
open_project -reset $core
set_top $top
add_files -cflags $flags [file join $src $source]
foreach f $testbench {add_files -tb -cflags $flags [file join $src $f]}
if {$core eq "SNN"} {
    set golden [file join $src golden_vectors.bin]
    if {![file isfile $golden]} {error "Missing SNN golden vectors: $golden"}
    add_files -tb [file join $src tb_classify.cpp]
    add_files -tb $golden
}
open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 8 -name default
set_clock_uncertainty $uncertainty
config_rtl -reset state -reset_level high
if {[llength $vectors]} {csim_design -argv "\"[lindex $vectors 0]\" \"[lindex $vectors 1]\""}
if {$core eq "SNN"} {csim_design}
csynth_design
export_design -format ip_catalog
set dest [file join $out ip $core]
file delete -force $dest
file copy [file join $core solution1 impl ip] $dest
if {![file exists [file join $dest component.xml]]} {error "HLS IP export missing: $core"}
exit
