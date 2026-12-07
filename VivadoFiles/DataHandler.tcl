proc create_datahandler_bd {} {
    set existing [get_files -quiet */DataHandler.bd]
    if {[llength $existing]} {
        open_bd_design $existing
        current_bd_design DataHandler
        if {[llength [get_bd_ports -quiet data_in]]} {return}
        set cells [get_bd_cells -quiet]
        if {[llength $cells]} {
            if {[lsort [get_property NAME $cells]] ne {Decimation Normalization SampleCDC}} {
                error "DataHandler contains additional modules; preserve the existing design."
            }
            delete_bd_objs [get_bd_nets]
            delete_bd_objs $cells
            delete_bd_objs [get_bd_ports]
        }
    } else {
        create_bd_design DataHandler
        current_bd_design DataHandler
    }

    create_bd_port -dir I -type clk fetch_clk
    set_property CONFIG.FREQ_HZ 5208333 [get_bd_ports fetch_clk]
    create_bd_port -dir I -type clk clk
    set_property CONFIG.FREQ_HZ 125000000 [get_bd_ports clk]
    create_bd_port -dir I -type rst rst
    set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
    create_bd_port -dir I -from 95 -to 0 data_in
    create_bd_port -dir I activate
    create_bd_port -dir O -from 95 -to 0 data_out
    create_bd_port -dir O data_ready

    create_bd_cell -type module -reference sample_cdc SampleCDC
    create_bd_cell -type module -reference imu_compensate Compensation
    create_bd_cell -type module -reference decimator Decimation
    create_bd_cell -type module -reference normalizer Normalization
    set_property CONFIG.FACTOR 16 [get_bd_cells Decimation]

    connect_bd_net [get_bd_ports fetch_clk] [get_bd_pins SampleCDC/fetch_clk]
    connect_bd_net [get_bd_ports clk] [get_bd_pins SampleCDC/clk] [get_bd_pins Compensation/clk] [get_bd_pins Decimation/clk] [get_bd_pins Normalization/clk]
    connect_bd_net [get_bd_ports rst] [get_bd_pins SampleCDC/rst]
    connect_bd_net [get_bd_ports data_in] [get_bd_pins SampleCDC/data_in]
    connect_bd_net [get_bd_ports activate] [get_bd_pins SampleCDC/activate]
    connect_bd_net [get_bd_pins SampleCDC/data_out] [get_bd_pins Compensation/sample_data]
    connect_bd_net [get_bd_pins SampleCDC/data_ready] [get_bd_pins Compensation/sample_valid]
    connect_bd_net [get_bd_pins SampleCDC/rst_out] [get_bd_pins Compensation/rst] [get_bd_pins Decimation/rst] [get_bd_pins Normalization/rst]
    # Temporary compensated bypass; insert the HLS filter between these two modules.
    connect_bd_net [get_bd_pins Compensation/out_data] [get_bd_pins Decimation/data_in]
    connect_bd_net [get_bd_pins Compensation/out_valid] [get_bd_pins Decimation/activate]
    connect_bd_net [get_bd_pins Decimation/data_out] [get_bd_pins Normalization/data_in]
    connect_bd_net [get_bd_pins Decimation/data_ready] [get_bd_pins Normalization/activate]
    connect_bd_net [get_bd_pins Normalization/data_out] [get_bd_ports data_out]
    connect_bd_net [get_bd_pins Normalization/data_ready] [get_bd_ports data_ready]
    regenerate_bd_layout
    validate_bd_design
    save_bd_design
}

proc attach_datahandler {} {
    if {[llength [get_bd_cells -quiet DataHandler_0]]} {return}
    set handler [create_bd_cell -type container -reference DataHandler DataHandler_0]
    set_property -dict [list CONFIG.ACTIVE_SIM_BD {DataHandler.bd} CONFIG.ACTIVE_SYNTH_BD {DataHandler.bd} CONFIG.ENABLE_DFX {0} CONFIG.LIST_SIM_BD {DataHandler.bd} CONFIG.LIST_SYNTH_BD {DataHandler.bd} CONFIG.LOCK_PROPAGATE {0}] $handler
    set_property SELECTED_SIM_MODEL rtl $handler
    connect_bd_net [get_bd_pins IMU_Data_fetcher_0/clk_out] [get_bd_pins DataHandler_0/fetch_clk]
    connect_bd_net [get_bd_ports sysclk] [get_bd_pins DataHandler_0/clk]
    connect_bd_net [get_bd_ports rst] [get_bd_pins DataHandler_0/rst]
    connect_bd_net [get_bd_pins IMU_Data_fetcher_0/dataOUT] [get_bd_pins DataHandler_0/data_in]
    connect_bd_net [get_bd_pins IMU_Data_fetcher_0/dataReady] [get_bd_pins DataHandler_0/activate]
    regenerate_bd_layout
    validate_bd_design
    save_bd_design
}

create_datahandler_bd
