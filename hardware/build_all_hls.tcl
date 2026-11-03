# Run from this directory; exports remain within the workspace source checkout.
set root [file dirname [file normalize [info script]]]
cd [file join $root PYNQ-3.1 boards ip hls]
foreach name {color_convert pixel_pack pixel_unpack trace_cntrl_32 trace_cntrl_64} {
    puts "ROBOT_HLS_START $name"
    set f [open [file join $name script.tcl] r]
    set script [read $f]
    close $f
    regsub -all -line {^exit[ \t]*$} $script {} script
    set script [string map {"open_solution \"solution1\"" "open_solution \"solution1\" -flow_target vivado"} $script]
    eval $script
    close_project
    puts "ROBOT_HLS_DONE $name"
}
puts "ROBOT_HLS_ALL_DONE"
exit
