# Provisional single clock-region partition (X1Y0).
# Resize once Direct CNN and SNN resource requirements are known.
# The configuration/ICAP region X1Y1 stays static.
create_pblock pblock_neural_network
add_cells_to_pblock [get_pblocks pblock_neural_network] [get_cells GestureIntegration_i/NeuralNetwork_0]
resize_pblock [get_pblocks pblock_neural_network] -add {SLICE_X50Y0:SLICE_X113Y49 DSP48_X3Y0:DSP48_X4Y19 RAMB18_X3Y0:RAMB18_X5Y19 RAMB36_X3Y0:RAMB36_X5Y9}
set_property RESET_AFTER_RECONFIG true [get_pblocks pblock_neural_network]
set_property SNAPPING_MODE ON [get_pblocks pblock_neural_network]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
