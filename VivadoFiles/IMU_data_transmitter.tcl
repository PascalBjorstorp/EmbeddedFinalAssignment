
################################################################
# This is a generated script based on design: IMU_data_transmitter
#
# Though there are limitations about the generated script,
# the main purpose of this utility is to make learning
# IP Integrator Tcl commands easier.
################################################################

namespace eval _tcl {
proc get_script_folder {} {
   set script_path [file normalize [info script]]
   set script_folder [file dirname $script_path]
   return $script_folder
}
}
variable script_folder
set script_folder [_tcl::get_script_folder]

################################################################
# Check if script is running in correct Vivado version.
################################################################
set scripts_vivado_version 2026.1
set current_vivado_version [version -short]

if { [string first $scripts_vivado_version $current_vivado_version] == -1 } {
   puts ""
   if { [string compare $scripts_vivado_version $current_vivado_version] > 0 } {
      catch {common::send_gid_msg -ssname BD::TCL -id 2042 -severity "ERROR" " This script was generated using Vivado <$scripts_vivado_version> and is being run in <$current_vivado_version> of Vivado. Sourcing the script failed since it was created with a future version of Vivado."}

   } else {
     catch {common::send_gid_msg -ssname BD::TCL -id 2041 -severity "ERROR" "This script was generated using Vivado <$scripts_vivado_version> and is being run in <$current_vivado_version> of Vivado. Please run the script in Vivado <$scripts_vivado_version> then open the design in Vivado <$current_vivado_version>. Upgrade the design by running \"Tools => Report => Report IP Status...\", then run write_bd_tcl to create an updated script."}

   }

   return 1
}

################################################################
# START
################################################################

# To test this script, run the following commands from Vivado Tcl console:
# source IMU_data_transmitter_script.tcl


# The design that will be created by this Tcl script contains the following 
# block design container source references:
# IMU_Data_fetcher, DataHandler, ps_side, bramHandling

# Please add the sources before sourcing this Tcl script.

# If there is no project opened, this script will create a
# project, but make sure you do not have an existing project
# <./myproj/project_1.xpr> in the current working folder.

set list_projs [get_projects -quiet]
if { $list_projs eq "" } {
   create_project project_1 myproj -part xc7z020clg400-1
   set_property BOARD_PART tul.com.tw:pynq-z2:part0:1.0 [current_project]
}


# CHANGE DESIGN NAME HERE
variable design_name
set design_name IMU_data_transmitter

# If you do not already have an existing IP Integrator design open,
# you can create a design using the following command:
#    create_bd_design $design_name

# Creating design if needed
set errMsg ""
set nRet 0

set cur_design [current_bd_design -quiet]
set list_cells [get_bd_cells -quiet]

if { ${design_name} eq "" } {
   # USE CASES:
   #    1) Design_name not set

   set errMsg "Please set the variable <design_name> to a non-empty value."
   set nRet 1

} elseif { ${cur_design} ne "" && ${list_cells} eq "" } {
   # USE CASES:
   #    2): Current design opened AND is empty AND names same.
   #    3): Current design opened AND is empty AND names diff; design_name NOT in project.
   #    4): Current design opened AND is empty AND names diff; design_name exists in project.

   if { $cur_design ne $design_name } {
      common::send_gid_msg -ssname BD::TCL -id 2001 -severity "INFO" "Changing value of <design_name> from <$design_name> to <$cur_design> since current design is empty."
      set design_name [get_property NAME $cur_design]
   }
   common::send_gid_msg -ssname BD::TCL -id 2002 -severity "INFO" "Constructing design in IPI design <$cur_design>..."

} elseif { ${cur_design} ne "" && $list_cells ne "" && $cur_design eq $design_name } {
   # USE CASES:
   #    5) Current design opened AND has components AND same names.

   set errMsg "Design <$design_name> already exists in your project, please set the variable <design_name> to another value."
   set nRet 1
} elseif { [get_files -quiet ${design_name}.bd] ne "" } {
   # USE CASES: 
   #    6) Current opened design, has components, but diff names, design_name exists in project.
   #    7) No opened design, design_name exists in project.

   set errMsg "Design <$design_name> already exists in your project, please set the variable <design_name> to another value."
   set nRet 2

} else {
   # USE CASES:
   #    8) No opened design, design_name not in project.
   #    9) Current opened design, has components, but diff names, design_name not in project.

   common::send_gid_msg -ssname BD::TCL -id 2003 -severity "INFO" "Currently there is no design <$design_name> in project, so creating one..."

   create_bd_design $design_name

   common::send_gid_msg -ssname BD::TCL -id 2004 -severity "INFO" "Making design <$design_name> as current_bd_design."
   current_bd_design $design_name

}

common::send_gid_msg -ssname BD::TCL -id 2005 -severity "INFO" "Currently the variable <design_name> is equal to \"$design_name\"."

if { $nRet != 0 } {
   catch {common::send_gid_msg -ssname BD::TCL -id 2006 -severity "ERROR" $errMsg}
   return $nRet
}

set bCheckIPsPassed 1
##################################################################
# CHECK Block Design Container Sources
##################################################################
set bCheckSources 1
set list_bdc_active "IMU_Data_fetcher, DataHandler, ps_side, bramHandling"

array set map_bdc_missing {}
set map_bdc_missing(ACTIVE) ""
set map_bdc_missing(BDC) ""

if { $bCheckSources == 1 } {
   set list_check_srcs "\ 
IMU_Data_fetcher \
DataHandler \
ps_side \
bramHandling \
"

   common::send_gid_msg -ssname BD::TCL -id 2056 -severity "INFO" "Checking if the following sources for block design container exist in the project: $list_check_srcs .\n\n"

   foreach src $list_check_srcs {
      if { [can_resolve_reference $src] == 0 } {
         if { [lsearch $list_bdc_active $src] != -1 } {
            set map_bdc_missing(ACTIVE) "$map_bdc_missing(ACTIVE) $src"
         } else {
            set map_bdc_missing(BDC) "$map_bdc_missing(BDC) $src"
         }
      }
   }

   if { [llength $map_bdc_missing(ACTIVE)] > 0 } {
      catch {common::send_gid_msg -ssname BD::TCL -id 2057 -severity "ERROR" "The following source(s) of Active variants are not found in the project: $map_bdc_missing(ACTIVE)" }
      common::send_gid_msg -ssname BD::TCL -id 2060 -severity "INFO" "Please add source files for the missing source(s) above."
      set bCheckIPsPassed 0
   }
   if { [llength $map_bdc_missing(BDC)] > 0 } {
      catch {common::send_gid_msg -ssname BD::TCL -id 2059 -severity "WARNING" "The following source(s) of variants are not found in the project: $map_bdc_missing(BDC)" }
      common::send_gid_msg -ssname BD::TCL -id 2060 -severity "INFO" "Please add source files for the missing source(s) above."
   }
}

if { $bCheckIPsPassed != 1 } {
  common::send_gid_msg -ssname BD::TCL -id 2023 -severity "WARNING" "Will not continue with creation of design due to the error(s) above."
  return 3
}

##################################################################
# DESIGN PROCs
##################################################################



# Procedure to create entire design; Provide argument to make
# procedure reusable. If parentCell is "", will use root.
proc create_root_design { parentCell } {

  variable script_folder
  variable design_name

  if { $parentCell eq "" } {
     set parentCell [get_bd_cells /]
  }

  # Get object for parentCell
  set parentObj [get_bd_cells $parentCell]
  if { $parentObj == "" } {
     catch {common::send_gid_msg -ssname BD::TCL -id 2090 -severity "ERROR" "Unable to find parent cell <$parentCell>!"}
     return
  }

  # Make sure parentObj is hier blk
  set parentType [get_property TYPE $parentObj]
  if { $parentType ne "hier" } {
     catch {common::send_gid_msg -ssname BD::TCL -id 2091 -severity "ERROR" "Parent <$parentObj> has TYPE = <$parentType>. Expected to be <hier>."}
     return
  }

  # Save current instance; Restore later
  set oldCurInst [current_bd_instance .]

  # Set parent object as current
  current_bd_instance $parentObj

  set_property -dict [list \
  SRC_RM_MAP./bramHandling_0.bramHandling {bramHandling_inst_0} \
  SRC_RM_MAP./ps_side_0.ps_side {ps_side_inst_0} \
  SRC_RM_MAP./DataHandler_0.DataHandler {DataHandler_inst_0} \
  SRC_RM_MAP./IMU_Data_fetcher_0.IMU_Data_fetcher {IMU_Data_fetcher_inst_0} \
] [get_bd_designs $design_name]


  # Create interface ports
  set FIXED_IO [ create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO ]

  set DDR [ create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR ]


  # Create ports
  set CS [ create_bd_port -dir O CS ]
  set led [ create_bd_port -dir O -from 7 -to 0 led ]
  set MOSI [ create_bd_port -dir O MOSI ]
  set SCLK [ create_bd_port -dir O SCLK ]
  set MISO [ create_bd_port -dir I MISO ]
  set sysclk [ create_bd_port -dir I -type clk sysclk ]
  set_property -dict [ list \
   CONFIG.FREQ_HZ {125000000} \
   CONFIG.PHASE {0.000} \
 ] $sysclk
  set rst [ create_bd_port -dir I -type rst rst ]
  set_property -dict [ list \
   CONFIG.POLARITY {ACTIVE_HIGH} \
 ] $rst
  set en [ create_bd_port -dir I en ]
  set sel [ create_bd_port -dir I -from 1 -to 0 sel ]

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
  set DataHandler_0 [ create_bd_cell -type container -reference DataHandler DataHandler_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {DataHandler.bd} \
    CONFIG.ACTIVE_SYNTH_BD {DataHandler.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {DataHandler.bd} \
    CONFIG.LIST_SYNTH_BD {DataHandler.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $DataHandler_0


  set_property SELECTED_SIM_MODEL rtl  $DataHandler_0

  # Create instance: ps_side_0, and set properties
  set ps_side_0 [ create_bd_cell -type container -reference ps_side ps_side_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {ps_side.bd} \
    CONFIG.ACTIVE_SYNTH_BD {ps_side.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {ps_side.bd} \
    CONFIG.LIST_SYNTH_BD {ps_side.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $ps_side_0


  set_property SELECTED_SIM_MODEL rtl  $ps_side_0

  # Create instance: bramHandling_0, and set properties
  set bramHandling_0 [ create_bd_cell -type container -reference bramHandling bramHandling_0 ]
  set_property -dict [list \
    CONFIG.ACTIVE_SIM_BD {bramHandling.bd} \
    CONFIG.ACTIVE_SYNTH_BD {bramHandling.bd} \
    CONFIG.ENABLE_DFX {0} \
    CONFIG.LIST_SIM_BD {bramHandling.bd} \
    CONFIG.LIST_SYNTH_BD {bramHandling.bd} \
    CONFIG.LOCK_PROPAGATE {0} \
  ] $bramHandling_0


  set_property SELECTED_SIM_MODEL rtl  $bramHandling_0

  # Create interface connections
  connect_bd_intf_net -intf_net ps_side_0_BRAM_PORTA [get_bd_intf_pins ps_side_0/BRAM_PORTA] [get_bd_intf_pins bramHandling_0/BRAM_PORTA]
  connect_bd_intf_net -intf_net ps_side_0_DDR [get_bd_intf_ports DDR] [get_bd_intf_pins ps_side_0/DDR]
  connect_bd_intf_net -intf_net ps_side_0_FIXED_IO [get_bd_intf_ports FIXED_IO] [get_bd_intf_pins ps_side_0/FIXED_IO]

  # Create port connections
  connect_bd_net -net IMU_Data_fetcher_0_CS  [get_bd_pins IMU_Data_fetcher_0/CS] \
  [get_bd_ports CS]
  connect_bd_net -net IMU_Data_fetcher_0_MOSI  [get_bd_pins IMU_Data_fetcher_0/MOSI] \
  [get_bd_ports MOSI]
  connect_bd_net -net IMU_Data_fetcher_0_SCLK  [get_bd_pins IMU_Data_fetcher_0/SCLK] \
  [get_bd_ports SCLK]
  connect_bd_net -net IMU_Data_fetcher_0_led  [get_bd_pins IMU_Data_fetcher_0/led] \
  [get_bd_ports led]
  connect_bd_net -net MISO_0_1  [get_bd_ports MISO] \
  [get_bd_pins IMU_Data_fetcher_0/MISO]
  connect_bd_net -net fetch_clk [get_bd_pins IMU_Data_fetcher_0/clk_out] [get_bd_pins DataHandler_0/fetch_clk]
  connect_bd_net -net activate_1  [get_bd_pins IMU_Data_fetcher_0/dataReady] \
  [get_bd_pins DataHandler_0/activate]
  connect_bd_net -net data_in_1  [get_bd_pins IMU_Data_fetcher_0/dataOUT] \
  [get_bd_pins DataHandler_0/data_in]
  connect_bd_net -net en_0_1  [get_bd_ports en] \
  [get_bd_pins IMU_Data_fetcher_0/en]
  connect_bd_net -net DataHandler_0_data_out  [get_bd_pins DataHandler_0/data_out] \
  [get_bd_pins bramHandling_0/sample_data]
  connect_bd_net -net DataHandler_0_data_ready  [get_bd_pins DataHandler_0/data_ready] \
  [get_bd_pins bramHandling_0/sample_valid]
  connect_bd_net -net rst_0_1  [get_bd_ports rst] \
  [get_bd_pins IMU_Data_fetcher_0/rst] \
  [get_bd_pins bramHandling_0/rst] \
  [get_bd_pins DataHandler_0/rst]
  connect_bd_net -net sel_0_1  [get_bd_ports sel] \
  [get_bd_pins DataHandler_0/sel]
  connect_bd_net -net sysclk_0_1  [get_bd_ports sysclk] \
  [get_bd_pins IMU_Data_fetcher_0/sysclk] \
  [get_bd_pins bramHandling_0/clk] \
  [get_bd_pins DataHandler_0/clk]

  # Create address segments
  assign_bd_address -offset 0x40000000 -range 0x00002000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs ps_side_0/axi_bram_ctrl_0/S_AXI/Mem0] -force


  # Restore current instance
  current_bd_instance $oldCurInst

  validate_bd_design
  save_bd_design
}
# End of create_root_design()


##################################################################
# MAIN FLOW
##################################################################

create_root_design ""


