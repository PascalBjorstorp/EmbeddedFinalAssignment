# Exported from GestureIntegration_v2 (GestureIntegration) with Vivado 2026.1.
create_bd_design GestureIntegration
current_bd_design GestureIntegration

# Create interface ports
set DDR [ create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR ]

set FIXED_IO [ create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO ]

# Create ports
set CS [ create_bd_port -dir O CS ]
set MOSI [ create_bd_port -dir O MOSI ]
set SCLK [ create_bd_port -dir O SCLK ]
set MISO [ create_bd_port -dir I MISO ]
set en [ create_bd_port -dir I en ]
set sysclk [ create_bd_port -dir I -type clk -freq_hz 125000000 sysclk ]
set rst [ create_bd_port -dir I -type rst rst ]
set_property -dict [ list \
 CONFIG.POLARITY {ACTIVE_HIGH} \
 ] $rst

# Create instance: IMU_Data_fetcher_0, and set properties
set IMU_Data_fetcher_0 [ create_bd_cell -type container -reference IMU_Data_fetcher IMU_Data_fetcher_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {IMU_Data_fetcher.bd} \
  CONFIG.ACTIVE_SYNTH_BD {IMU_Data_fetcher.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {IMU_Data_fetcher.bd} \
  CONFIG.LIST_SYNTH_BD {IMU_Data_fetcher.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $IMU_Data_fetcher_0

set_property SELECTED_SIM_MODEL rtl  $IMU_Data_fetcher_0

# Create instance: DataHandler_0, and set properties
set DataHandler_0 [ create_bd_cell -type container -reference DataHandler_parallel DataHandler_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {DataHandler_parallel.bd} \
  CONFIG.ACTIVE_SYNTH_BD {DataHandler_parallel.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {DataHandler_parallel.bd} \
  CONFIG.LIST_SYNTH_BD {DataHandler_parallel.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $DataHandler_0

set_property SELECTED_SIM_MODEL rtl  $DataHandler_0

# Create instance: bramHandling_0, and set properties
set bramHandling_0 [ create_bd_cell -type container -reference bramHandling_gesture bramHandling_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {bramHandling_gesture.bd} \
  CONFIG.ACTIVE_SYNTH_BD {bramHandling_gesture.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {bramHandling_gesture.bd} \
  CONFIG.LIST_SYNTH_BD {bramHandling_gesture.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $bramHandling_0

set_property SELECTED_SIM_MODEL rtl  $bramHandling_0

# Create instance: ps_side_0, and set properties
set ps_side_0 [ create_bd_cell -type container -reference ps_side_gesture ps_side_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {ps_side_gesture.bd} \
  CONFIG.ACTIVE_SYNTH_BD {ps_side_gesture.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {ps_side_gesture.bd} \
  CONFIG.LIST_SYNTH_BD {ps_side_gesture.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $ps_side_0

set_property SELECTED_SIM_MODEL rtl  $ps_side_0

# Create instance: Inference_0, and set properties
set Inference_0 [ create_bd_cell -type container -reference Inference Inference_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {Inference.bd} \
  CONFIG.ACTIVE_SYNTH_BD {Inference.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {Inference.bd} \
  CONFIG.LIST_SYNTH_BD {Inference.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $Inference_0

set_property SELECTED_SIM_MODEL rtl  $Inference_0

# Create instance: DFX_0, and set properties
set DFX_0 [ create_bd_cell -type container -reference DFX DFX_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {DFX.bd} \
  CONFIG.ACTIVE_SYNTH_BD {DFX.bd} \
  CONFIG.ENABLE_DFX {0} \
  CONFIG.LIST_SIM_BD {DFX.bd} \
  CONFIG.LIST_SYNTH_BD {DFX.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $DFX_0

set_property SELECTED_SIM_MODEL rtl  $DFX_0

# Create instance: NeuralNetwork_0, and set properties
set NeuralNetwork_0 [ create_bd_cell -type container -reference GeoCNN NeuralNetwork_0 ]
set_property -dict [list \
  CONFIG.ACTIVE_SIM_BD {GeoCNN.bd} \
  CONFIG.ACTIVE_SYNTH_BD {GeoCNN.bd} \
  CONFIG.ENABLE_DFX {1} \
  CONFIG.LIST_SIM_BD {GeoCNN.bd:Direct_CNN.bd:SNN.bd} \
  CONFIG.LIST_SYNTH_BD {GeoCNN.bd:Direct_CNN.bd:SNN.bd} \
  CONFIG.LOCK_PROPAGATE {0} \
] $NeuralNetwork_0

set_property SELECTED_SIM_MODEL rtl  $NeuralNetwork_0

# Create interface connections
connect_bd_intf_net -intf_net DFX_0_M_AXI_MEM [get_bd_intf_pins DFX_0/M_AXI_MEM] [get_bd_intf_pins ps_side_0/S_AXI_DFX]
connect_bd_intf_net -intf_net ps_side_0_BRAM_PORTA [get_bd_intf_pins ps_side_0/BRAM_PORTA] [get_bd_intf_pins bramHandling_0/BRAM_PORTA]
connect_bd_intf_net -intf_net ps_side_0_DDR [get_bd_intf_ports DDR] [get_bd_intf_pins ps_side_0/DDR]
connect_bd_intf_net -intf_net ps_side_0_FIXED_IO [get_bd_intf_ports FIXED_IO] [get_bd_intf_pins ps_side_0/FIXED_IO]
connect_bd_intf_net -intf_net ps_side_0_M_AXI_DFX [get_bd_intf_pins ps_side_0/M_AXI_DFX] [get_bd_intf_pins DFX_0/S_AXI_REG]

# Create port connections
connect_bd_net -net DFX_0_cfg_ready  [get_bd_pins DFX_0/cfg_ready] \
[get_bd_pins Inference_0/cfg_ready] \
[get_bd_pins NeuralNetwork_0/rst_n]
connect_bd_net -net DFX_0_nn_ready  [get_bd_pins DFX_0/nn_ready] \
[get_bd_pins Inference_0/nn_ready]
connect_bd_net -net DFX_0_nn_result_valid  [get_bd_pins DFX_0/nn_result_valid] \
[get_bd_pins Inference_0/nn_result_valid]
connect_bd_net -net DataHandler_0_sample_data  [get_bd_pins DataHandler_0/sample_data] \
[get_bd_pins bramHandling_0/sample_data] \
[get_bd_pins Inference_0/sample_data]
connect_bd_net -net DataHandler_0_sample_reset  [get_bd_pins DataHandler_0/sample_reset] \
[get_bd_pins bramHandling_0/rst] \
[get_bd_pins Inference_0/rst]
connect_bd_net -net DataHandler_0_sample_valid  [get_bd_pins DataHandler_0/sample_valid] \
[get_bd_pins bramHandling_0/sample_valid] \
[get_bd_pins Inference_0/sample_valid]
connect_bd_net -net IMU_Data_fetcher_0_CS  [get_bd_pins IMU_Data_fetcher_0/CS] \
[get_bd_ports CS]
connect_bd_net -net IMU_Data_fetcher_0_MOSI  [get_bd_pins IMU_Data_fetcher_0/MOSI] \
[get_bd_ports MOSI]
connect_bd_net -net IMU_Data_fetcher_0_SCLK  [get_bd_pins IMU_Data_fetcher_0/SCLK] \
[get_bd_ports SCLK]
connect_bd_net -net IMU_Data_fetcher_0_clk_out  [get_bd_pins IMU_Data_fetcher_0/clk_out] \
[get_bd_pins DataHandler_0/fetch_clk]
connect_bd_net -net IMU_Data_fetcher_0_dataOUT  [get_bd_pins IMU_Data_fetcher_0/dataOUT] \
[get_bd_pins DataHandler_0/data_in]
connect_bd_net -net IMU_Data_fetcher_0_dataReady  [get_bd_pins IMU_Data_fetcher_0/dataReady] \
[get_bd_pins DataHandler_0/activate]
connect_bd_net -net Inference_0_cfg_request  [get_bd_pins Inference_0/cfg_request] \
[get_bd_pins DFX_0/cfg_request]
connect_bd_net -net Inference_0_cfg_target  [get_bd_pins Inference_0/cfg_target] \
[get_bd_pins DFX_0/cfg_target]
connect_bd_net -net Inference_0_nn_data  [get_bd_pins Inference_0/nn_data] \
[get_bd_pins NeuralNetwork_0/nn_data]
connect_bd_net -net Inference_0_nn_valid  [get_bd_pins Inference_0/nn_valid] \
[get_bd_pins NeuralNetwork_0/nn_valid]
connect_bd_net -net Inference_0_result_bits  [get_bd_pins Inference_0/result_bits] \
[get_bd_pins bramHandling_0/result_bits]
connect_bd_net -net Inference_0_result_publish  [get_bd_pins Inference_0/result_publish] \
[get_bd_pins bramHandling_0/result_publish]
connect_bd_net -net Inference_0_result_sequence  [get_bd_pins Inference_0/result_sequence] \
[get_bd_pins bramHandling_0/result_sequence]
connect_bd_net -net MISO_1  [get_bd_ports MISO] \
[get_bd_pins IMU_Data_fetcher_0/MISO]
connect_bd_net -net NeuralNetwork_0_nn_class  [get_bd_pins NeuralNetwork_0/nn_class] \
[get_bd_pins Inference_0/nn_class]
connect_bd_net -net NeuralNetwork_0_nn_ready  [get_bd_pins NeuralNetwork_0/nn_ready] \
[get_bd_pins DFX_0/rp_ready]
connect_bd_net -net NeuralNetwork_0_nn_result_valid  [get_bd_pins NeuralNetwork_0/nn_result_valid] \
[get_bd_pins DFX_0/rp_result_valid]
connect_bd_net -net cfg_done_1  [get_bd_pins DFX_0/cfg_done] \
[get_bd_pins Inference_0/cfg_done]
connect_bd_net -net commit_count_1  [get_bd_pins bramHandling_0/commit_count] \
[get_bd_pins Inference_0/commit_count]
connect_bd_net -net commit_valid_1  [get_bd_pins bramHandling_0/commit_valid] \
[get_bd_pins Inference_0/commit_valid]
connect_bd_net -net en_1  [get_bd_ports en] \
[get_bd_pins IMU_Data_fetcher_0/en]
connect_bd_net -net ps_side_0_capture_rst  [get_bd_pins ps_side_0/capture_rst] \
[get_bd_pins IMU_Data_fetcher_0/rst] \
[get_bd_pins DataHandler_0/rst]
connect_bd_net -net ps_side_0_icap_clk  [get_bd_pins ps_side_0/icap_clk] \
[get_bd_pins DFX_0/icap_clk]
connect_bd_net -net ps_side_0_icap_rst_n  [get_bd_pins ps_side_0/icap_rst_n] \
[get_bd_pins DFX_0/icap_rst_n]
connect_bd_net -net ps_side_0_rst_n  [get_bd_pins ps_side_0/rst_n] \
[get_bd_pins DFX_0/rst_n]
connect_bd_net -net rst_1  [get_bd_ports rst] \
[get_bd_pins ps_side_0/rst]
connect_bd_net -net sysclk_1  [get_bd_ports sysclk] \
[get_bd_pins IMU_Data_fetcher_0/sysclk] \
[get_bd_pins DataHandler_0/clk] \
[get_bd_pins bramHandling_0/clk] \
[get_bd_pins ps_side_0/clk] \
[get_bd_pins Inference_0/clk] \
[get_bd_pins DFX_0/clk] \
[get_bd_pins NeuralNetwork_0/clk]

# Create address segments
assign_bd_address -offset 0x40030000 -range 0x00001000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs DFX_0/Arm/S_AXI/Reg] -force
assign_bd_address -offset 0x40020000 -range 0x00001000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs DFX_0/Controller/s_axi_reg/Reg] -force
assign_bd_address -offset 0x40000000 -range 0x00004000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs ps_side_0/axi_bram_ctrl_0/S_AXI/Mem0] -force
assign_bd_address -offset 0x00000000 -range 0x20000000 -target_address_space [get_bd_addr_spaces DFX_0/Controller/Data] [get_bd_addr_segs ps_side_0/processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM] -force

regenerate_bd_layout
validate_bd_design
save_bd_design
