# Package the exact-pin classifier using the generated, bit-exact HLS RTL.
set root [file dirname [file dirname [file normalize [info script]]]]
if {$argc != 2} {error "Usage: package_snn_classifier.tcl <HLS work dir> <IP directory>"}
set hls [file normalize [lindex $argv 0]]
set dest [file normalize [lindex $argv 1]]
set rtl [file join $hls hls syn verilog]
set sources [glob -nocomplain -directory $rtl *.v]
set roms [glob -nocomplain -directory $rtl *.dat]
if {![file isfile [file join $rtl SNN.v]] || ![llength $roms]} {error "Missing synthesized SNN RTL or ROMs: $rtl"}

create_project -force snn_pin_packaging [file join $hls pin_packaging] -part xc7z020clg400-1
set_property target_language Verilog [current_project]
add_files -norecurse [concat $sources $roms [list [file join $root VivadoFiles NeuralNetwork snn_classifier.v]]]
set_property top snn_classifier [current_fileset]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $dest -vendor embeddedfinalassignment -library user -taxonomy /UserIP \
    -import_files -force_update_compile_order
set core [ipx::current_core]
set_property display_name {SNN Classifier} $core
set_property description {Validated v3-0002 classifier. nn_start captures one signed Q12 IMU sample.} $core
foreach {name signal logical} {
    clk clock CLK
    rst reset RST
} {
    set intf [ipx::get_bus_interfaces $name -of_objects $core]
    if {![llength $intf]} {
        set intf [ipx::add_bus_interface $name $core]
        set_property interface_mode slave $intf
        set_property abstraction_type_vlnv xilinx.com:signal:${signal}_rtl:1.0 $intf
        set_property bus_type_vlnv xilinx.com:signal:${signal}:1.0 $intf
        set_property physical_name $name [ipx::add_port_map $logical $intf]
    }
}
set clk [ipx::get_bus_interfaces clk -of_objects $core]
set rst [ipx::get_bus_interfaces rst -of_objects $core]
foreach {intf param value} [list $clk ASSOCIATED_RESET rst $clk FREQ_HZ 125000000 $rst POLARITY ACTIVE_HIGH] {
    set prop [ipx::get_bus_parameters $param -of_objects $intf]
    if {![llength $prop]} {set prop [ipx::add_bus_parameter $param $intf]}
    set_property value $value $prop
}
ipx::check_integrity -quiet $core
ipx::save_core $core
ipx::archive_core [file join $dest SNN_Classifier.zip] $core
puts "Packaged [get_property vlnv $core] in $dest"
