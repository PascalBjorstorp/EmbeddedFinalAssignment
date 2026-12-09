# Run in the open EmbeddedFinalAss project, or source from Vivado batch mode.
proc add_direct_cnn_to_gesture {root} {
    set project_file [file join $root Vivado EmbeddedFinalAss.xpr]
    if {![llength [get_projects -quiet]]} {
        open_project $project_file
    }
    set project [current_project]
    set actual [file normalize [file join [get_property DIRECTORY $project] [get_property NAME $project].xpr]]
    if {$actual ne $project_file} {
        error "Open $project_file before adding the Direct CNN."
    }
    set parent [get_runs gesture_impl]
    set top [get_files -quiet */GestureIntegration.bd]
    if {[llength $top] != 1 || [llength $parent] != 1} {
        error "Expected the existing GestureIntegration design and gesture_impl run."
    }

    update_ip_catalog -rebuild
    if {![llength [get_ipdefs -all xilinx.com:hls:direct_cnn:1.0]]} {
        error "Install the direct_cnn HLS IP in the project's IP repository first."
    }
    if {![llength [get_files -quiet */CNN_NN.bd]]} {
        source [file join $root VivadoFiles NeuralNetwork CNN_NN.tcl]
    }
    open_bd_design $top
    current_bd_design GestureIntegration
    set partition [get_bd_cells NeuralNetwork_0]
    foreach property {LIST_SYNTH_BD LIST_SIM_BD} {
        set designs [split [get_property CONFIG.$property $partition] :]
        if {"CNN_NN.bd" ni $designs} {
            lappend designs CNN_NN.bd
            set_property CONFIG.$property [join $designs :] $partition
        }
    }
    validate_bd_design
    save_bd_design
    generate_target all $top

    set boundary GestureIntegration_i/NeuralNetwork_0
    foreach {configuration module child} {
        gesture_config_direct CNN_NN_inst_0 gesture_impl_direct
        gesture_config_snn SNN_NN_inst_0 gesture_impl_snn
    } {
        if {![llength [get_pr_configurations -quiet $configuration]]} {
            create_pr_configuration -name $configuration -partitions [list $boundary:$module]
        }
        if {![llength [get_runs -quiet $child]]} {
            create_run $child -parent_run $parent -flow [get_property FLOW $parent] \
                -constrset [get_property CONSTRSET $parent] -strategy [get_property STRATEGY $parent] \
                -pr_config $configuration
        }
        puts "$child: $configuration -> $module"
    }
    current_run -implementation $parent
    puts "GestureIntegration DFX modules: [get_property CONFIG.LIST_SYNTH_BD $partition]"
}

add_direct_cnn_to_gesture [file dirname [file dirname [file normalize [info script]]]]
