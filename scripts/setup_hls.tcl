# Build an HLS core from the tracked sources into a shared IP repository.
set root [file dirname [file dirname [file normalize [info script]]]]
set out [file normalize $::env(IMU_BUILD_DIR)]
set core $::env(IMU_HLS_CORE)
if {$core ni {imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn direct_cnn SNNClassify}} {error "Unknown HLS core: $core"}
if {$core eq "direct_cnn"} {
    set src [file join $root VitisFiles hls CNN_direct]
} elseif {$core eq "SNNClassify"} {
    set src [file join $root VitisFiles hls SNN]
} else {
    set src [file join $root VitisFiles hls $core]
}
file mkdir [file join $out hls $core]
file mkdir [file join $out ip]
cd [file join $out hls $core]
open_project -reset $core
set_top $core
set simulate 0
if {$core eq "direct_cnn"} {
    set direct_export [file join $out direct_cnn_hls]
    foreach required {direct_cnn_constants.h validation_input_q12.txt validation_expected_fixed.txt} {
        if {![file isfile [file join $direct_export $required]]} {
            set direct_export [file join $src model]
            break
        }
    }
    foreach required {direct_cnn_constants.h validation_input_q12.txt validation_expected_fixed.txt} {
        if {![file isfile [file join $direct_export $required]]} {
            error "Missing HLS model artifact [file join $direct_export $required]; regenerate it with CNN_direct/direct_cnn_hls_export.py."
        }
    }
    add_files -cflags "-I$direct_export" [file join $src $core.cpp]
    add_files -tb [file join $src tb_direct_cnn.cpp]
    set test_input [file join $direct_export validation_input_q12.txt]
    set test_expected [file join $direct_export validation_expected_fixed.txt]
    set simulation_args "\"$test_input\" \"$test_expected\""
    set simulate 1
} elseif {$core eq "SNNClassify"} {
    add_files [file join $src SNN.cpp]
    set vectors [file join $src test_data snn_vectors.bin]
    if {[file isfile $vectors]} {
        add_files -tb [file join $src tb_snn.cpp]
        add_files -tb [file join $src test_data]
        set simulation_args --class-only
        set simulate 1
    } else {
        puts "SNN golden vectors are optional for synthesis. Skipping SNNClassify C simulation."
    }
} else {
    add_files [file join $src $core.cpp]
    set testbench {imu_compensate {tb_imu_compensate.cpp imu_comp} geometry_features {tb_geometry_features.cpp features}
                   geometry_cnn {tb_geometry_cnn.cpp geometry ../geometry_features/geometry_features.cpp}}
    if {[dict exists $testbench $core]} {
        lassign [dict get $testbench $core] test_source prefix test_extra
        set test_input [file join $src test_data ${prefix}_in.txt]
        set test_expected [file join $src test_data ${prefix}_expected.txt]
        if {![file isfile $test_input] || ![file isfile $test_expected]} {
            error "Missing regression vectors for $core"
        }
        add_files -tb [file join $src $test_source]
        foreach extra $test_extra {add_files -tb [file join $src $extra]}
        set simulation_args "\"$test_input\" \"$test_expected\""
        set simulate 1
    }
}
open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1
create_clock -period 8 -name default
set_clock_uncertainty [expr {$core in {direct_cnn SNNClassify} ? "20%" : "12%"}]
if {$core eq "imu_compensate"} {
    # Register the shared multiplier operands before the DSP.
    config_op mul -impl dsp -latency 2
}
config_rtl -reset state -reset_level high
if {$simulate} {
    csim_design -argv $simulation_args
}
csynth_design
export_design -format ip_catalog
set dest [file join $out ip $core]
file delete -force $dest
file copy [file join $core solution1 impl ip] $dest
if {![file exists [file join $dest component.xml]]} {error "HLS IP export missing: $core"}
exit
