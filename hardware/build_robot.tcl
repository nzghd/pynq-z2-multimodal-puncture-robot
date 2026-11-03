# Run: vivado -mode batch -source build_robot.tcl -tclargs PYNQ_ROOT OUTPUT_DIR
# PYNQ v3.1 source tree, with its five HLS IPs built by the official build_ip.tcl.
# All outputs are placed under OUTPUT_DIR. Never modifies system/base.bit.
if {$argc != 2} { error "Arguments: PYNQ_ROOT OUTPUT_DIR" }
set here [file dirname [file normalize [info script]]]
set repo [file normalize [lindex $argv 0]]
set out [file normalize [lindex $argv 1]]
set source_dir [file join $repo boards Pynq-Z2 base]
set current_version [version -short]
if {$current_version ni {2024.1 2024.2}} { error "Reviewed versions are 2024.1 and 2024.2" }
if {[file exists [file join $out robot_base.xpr]]} { error "Use a NEW output directory" }
file mkdir $out
create_project robot_base $out -part xc7z020clg400-1
set input [open [file join $source_dir base.tcl] r]
set body [read $input]
close $input
# Explicit, local forward-version adaptation; IP validation/build reports decide
# compatibility. This is not a claim that 2024.2 equals the official 2024.1 build.
if {$current_version eq "2024.2"} {
    if {[string first "set scripts_vivado_version 2024.1" $body] < 0} {
        error "Unexpected upstream script revision"
    }
    set body [string map {"set scripts_vivado_version 2024.1" "set scripts_vivado_version 2024.2"} $body]
}
set generated [file join $out base_version_adapted.tcl]
set fd [open $generated w]; puts -nonewline $fd $body; close $fd
cd $source_dir
set result [source $generated]
if {$result ne "" && $result ne "0"} { error "Base creation failed: $result" }
current_bd_design base
add_files -norecurse [file join $here robot_io.v]
update_compile_order -fileset sources_1
create_bd_cell -type module -reference robot_io robot_io_0
set bus [get_bd_cells ps7_0_axi_periph]
if {[get_property CONFIG.NUM_MI $bus] != 8} { error "Unexpected base interconnect" }
set_property CONFIG.NUM_MI 10 $bus
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 robot_gpio
set_property -dict [list CONFIG.C_GPIO_WIDTH 32 CONFIG.C_IS_DUAL 0 CONFIG.C_DOUT_DEFAULT 0x00000000 CONFIG.C_TRI_DEFAULT 0xFFFFFFFF] [get_bd_cells robot_gpio]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 robot_uart
set_property -dict [list CONFIG.C_BAUDRATE 115200 CONFIG.C_DATA_BITS 8 CONFIG.C_USE_PARITY 0] [get_bd_cells robot_uart]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M08_AXI] [get_bd_intf_pins robot_gpio/S_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M09_AXI] [get_bd_intf_pins robot_uart/S_AXI]
foreach p {robot_gpio/s_axi_aclk robot_uart/s_axi_aclk robot_io_0/clk ps7_0_axi_periph/M08_ACLK ps7_0_axi_periph/M09_ACLK} {
    connect_bd_net [get_bd_pins ps7_0/FCLK_CLK0] [get_bd_pins $p]
}
foreach p {robot_gpio/s_axi_aresetn robot_uart/s_axi_aresetn robot_io_0/resetn ps7_0_axi_periph/M08_ARESETN ps7_0_axi_periph/M09_ARESETN} {
    connect_bd_net [get_bd_pins rst_ps7_0_fclk0/peripheral_aresetn] [get_bd_pins $p]
}
connect_bd_net [get_bd_pins robot_gpio/gpio_io_o] [get_bd_pins robot_io_0/cpu_o]
connect_bd_net [get_bd_pins robot_gpio/gpio_io_t] [get_bd_pins robot_io_0/cpu_t]
connect_bd_net [get_bd_pins robot_gpio/gpio_io_i] [get_bd_pins robot_io_0/cpu_i]
connect_bd_net [get_bd_pins robot_uart/tx] [get_bd_pins robot_io_0/uart_tx]
connect_bd_net [get_bd_pins robot_uart/rx] [get_bd_pins robot_io_0/uart_rx]
# Replace the entire external Arduino digital header, keeping identical physical
# port names so the OFFICIAL base.xdc continues to define every physical pin.
delete_bd_objs [get_bd_intf_ports arduino_gpio]
create_bd_port -dir IO -from 19 -to 0 arduino_gpio_tri_io
connect_bd_net [get_bd_ports arduino_gpio_tri_io] [get_bd_pins robot_io_0/arduino_gpio_tri_io]
assign_bd_address -offset 0x43C80000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7_0/Data] [get_bd_addr_segs robot_gpio/S_AXI/Reg]
assign_bd_address -offset 0x43C90000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7_0/Data] [get_bd_addr_segs robot_uart/S_AXI/Reg]
validate_bd_design
save_bd_design
set bd [get_files */base.bd]
set_property synth_checkpoint_mode None $bd
set_property generate_synth_checkpoint false $bd
generate_target all $bd
set wrappers [make_wrapper -files $bd -top]
add_files -norecurse $wrappers
set_property top base_wrapper [current_fileset]
add_files -fileset constrs_1 -norecurse [file join $source_dir vivado constraints base.xdc]
add_files -fileset constrs_1 -norecurse [file join $here robot_inputs.xdc]
update_compile_order -fileset sources_1
source [file join $here implement_global.tcl]
