set root [file dirname [file normalize [info script]]]
create_project robot_io_test [file join $root rtl_sim_[clock seconds]] -part xc7z020clg400-1
add_files [file join $root robot_io.v]
add_files -fileset sim_1 [file join $root tb_robot_io.v]
set_property top tb_robot_io [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
exit
