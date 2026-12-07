# Vitis HLS flow for imu_compensate: C simulation, synthesis, IP export.
#
#   source <Vivado install>/Vitis/settings64.sh
#   mkdir -p build && cd build
#   vitis-run --mode hls --tcl ../run_hls.tcl
#
# The project is created in the current directory (build/), the sources are read from here.
# Result: imu_compensate_ip.zip next to this script (Vivado: Settings > IP > Repository).
set src [file dirname [file normalize [info script]]]

open_project -reset imu_compensate_prj
set_top imu_compensate
add_files $src/imu_compensate.cpp
add_files -tb $src/tb_imu_compensate.cpp
add_files -tb $src/test_data

open_solution -reset solution1 -flow_target vivado
set_part xc7z020clg400-1                 ;# PYNQ-Z2
create_clock -period 8 -name default     ;# 125 MHz, the DataHandler "clk"
config_rtl -reset state -reset_level high ;# ap_rst (= SampleCDC/rst_out) also clears the filter state

csim_design -argv "$src/test_data/imu_comp_in.txt $src/test_data/imu_comp_expected.txt"
csynth_design

export_design -format ip_catalog -output $src/imu_compensate_ip.zip
exit
