# Source in the existing Vivado project. Run build_imu_rate_test to export an XSA.
set rate_test_source_dir [file dirname [file normalize [info script]]]
set rate_test_design IMU_data_transmitter_rate_test

proc create_imu_rate_test {source_dir design_name} {
    set original [get_files -quiet */IMU_data_transmitter.bd]
    if {[llength $original] != 1} {
        error "Open the Vivado project containing IMU_data_transmitter.bd first."
    }

    set existing [get_files -quiet */${design_name}.bd]
    if {[llength $existing] != 0} {
        open_bd_design $existing
        if {[llength [get_bd_cells -quiet imu_fetcher]] != 0} {
            validate_bd_design
            return
        }
        if {[llength [get_bd_cells -quiet]] != 0} {
            error "The rate-test design already contains a different design."
        }
    }

    uplevel #0 [list source [file join $source_dir IMU_Data_fetcher_rate_test.tcl]]
    set writer [file join $source_dir bram_writer_v2.vhd]
    if {[llength [get_files -quiet $writer]] == 0} {
        add_files -norecurse $writer
    }
    update_compile_order -fileset sources_1

    open_bd_design $original
    set original_cells [get_bd_cells {
        processing_system7_0 smartconnect_0 axi_bram_ctrl_0 blk_mem_gen_0 rst_ps7_0_50M
    }]
    set original_axi [get_bd_intf_nets {
        processing_system7_0_M_AXI_GP0 smartconnect_0_M00_AXI axi_bram_ctrl_0_BRAM_PORTA
    }]
    if {[llength $existing] == 0} {
        create_bd_design $design_name
    } else {
        current_bd_design $design_name
    }
    copy_bd_objs -from_design IMU_data_transmitter / [concat $original_cells $original_axi]

    create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR
    create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO
    foreach interface {DDR FIXED_IO} {
        connect_bd_intf_net [get_bd_intf_ports $interface] [get_bd_intf_pins processing_system7_0/$interface]
    }
    connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
        [get_bd_pins smartconnect_0/aclk] [get_bd_pins axi_bram_ctrl_0/s_axi_aclk] [get_bd_pins rst_ps7_0_50M/slowest_sync_clk]
    connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_0_50M/ext_reset_in]
    connect_bd_net [get_bd_pins rst_ps7_0_50M/peripheral_aresetn] \
        [get_bd_pins smartconnect_0/aresetn] [get_bd_pins axi_bram_ctrl_0/s_axi_aresetn]

    create_bd_cell -type container -reference IMU_Data_fetcher_rate_test imu_fetcher
    create_bd_cell -type module -reference bram_writer_v2 bram_writer_0

    create_bd_port -dir I -type clk -freq_hz 125000000 sysclk
    create_bd_port -dir I -type rst rst
    set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
    foreach port {en MISO} { create_bd_port -dir I $port }
    foreach port {MOSI SCLK CS} { create_bd_port -dir O $port }
    create_bd_port -dir O -from 7 -to 0 led
    foreach port {sysclk rst en MISO MOSI SCLK CS led} {
        connect_bd_net [get_bd_ports $port] [get_bd_pins imu_fetcher/$port]
    }
    connect_bd_net [get_bd_ports rst] [get_bd_pins bram_writer_0/rst] [get_bd_pins blk_mem_gen_0/rstb]
    connect_bd_net [get_bd_pins imu_fetcher/clk_out] \
        [get_bd_pins bram_writer_0/clk] [get_bd_pins blk_mem_gen_0/clkb]

    foreach {from to} {
        dataOUT       sample_data
        dataReady     sample_valid
        sample_index  sample_index
        active_odr_hz sample_odr_hz
        active_mode   sample_mode
        active_preset sample_preset
    } {
        connect_bd_net [get_bd_pins imu_fetcher/$from] [get_bd_pins bram_writer_0/$to]
    }
    foreach {from to} {bram_addr addrb bram_din dinb bram_en enb bram_we web} {
        connect_bd_net [get_bd_pins bram_writer_0/$from] [get_bd_pins blk_mem_gen_0/$to]
    }

    set_property range 16K [get_bd_addr_segs processing_system7_0/Data/SEG_axi_bram_ctrl_0_Mem0]
    validate_bd_design
    save_bd_design
}

proc build_imu_rate_test {{output_xsa ""}} {
    global rate_test_source_dir rate_test_design
    set design_file [get_files */${rate_test_design}.bd]
    set top ${rate_test_design}_wrapper
    set project_dir [get_property DIRECTORY [current_project]]
    if {$output_xsa eq ""} {
        set output_xsa [file join $project_dir ${top}.xsa]
    }
    set output_xsa [file normalize $output_xsa]

    set original_top [get_property TOP [get_filesets sources_1]]
    set constraint_set rate_test_constraints
    set synth_run synth_rate_test
    set impl_run impl_rate_test

    try {
        if {[llength [get_files -quiet */${top}.v*]] == 0} {
            add_files -norecurse [make_wrapper -files $design_file -top]
        }
        set_property TOP $top [get_filesets sources_1]
        update_compile_order -fileset sources_1

        if {[llength [get_filesets -quiet $constraint_set]] == 0} {
            create_fileset -constrset $constraint_set
        }
        foreach xdc {{PYNQ-Z2 v1.0.xdc} rate_test_clock.xdc} {
            set xdc_path [file join $rate_test_source_dir $xdc]
            if {[lsearch -exact [get_files -quiet -of_objects [get_filesets $constraint_set]] $xdc_path] < 0} {
                add_files -norecurse -fileset $constraint_set [list $xdc_path]
            }
        }
        if {[llength [get_runs -quiet $synth_run]] == 0} {
            create_run $synth_run -flow [get_property FLOW [get_runs synth_1]] \
                -srcset sources_1 -constrset $constraint_set
        }
        if {[llength [get_runs -quiet $impl_run]] == 0} {
            create_run $impl_run -flow [get_property FLOW [get_runs impl_1]] \
                -parent_run $synth_run -constrset $constraint_set
        }

        reset_run $synth_run
        launch_runs $impl_run -to_step write_bitstream -jobs 4
        wait_on_run $impl_run
        set bitstream [file join [get_property DIRECTORY [get_runs $impl_run]] ${top}.bit]
        if {![string match "write_bitstream Complete*" [get_property STATUS [get_runs $impl_run]]] ||
            ![file isfile $bitstream]} {
            error "The rate-test bitstream build failed. See the $impl_run and $synth_run logs."
        }
        open_run $impl_run
        write_hw_platform -fixed -include_bit -force -file $output_xsa
        close_design
        puts "Vitis hardware export: $output_xsa"
    } finally {
        set_property TOP $original_top [get_filesets sources_1]
        update_compile_order -fileset sources_1
    }
}

create_imu_rate_test $rate_test_source_dir $rate_test_design
