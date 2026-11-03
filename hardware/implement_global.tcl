# Called with an open robot_base project and variable 'out'.
set_param general.maxThreads 4
set data_dir [file join $out robot_base.gen sources_1 bd base ip base_dvi2rgb_0_0 src]
foreach data [glob -directory $data_dir *_edid.data] {
    file copy -force $data [file join $out [file tail $data]]
}
# VHDL TEXTIO in the upstream HDMI-input EDID ROM opens a relative filename.
# Project run launchers stage these assets automatically; in-process synthesis
# must stage them explicitly and use that output directory as its working path.
cd $out
report_ip_status -file [file join $out ip_status.txt]
synth_design -top base_wrapper -part xc7z020clg400-1 -flatten_hierarchy rebuilt
source [file join $here fix_video_timing.tcl]
write_checkpoint -force [file join $out post_synth.dcp]
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -file [file join $out timing_summary.txt]
report_bus_skew -file [file join $out bus_skew.txt]
check_timing -verbose -file [file join $out check_timing.txt]
report_utilization -file [file join $out utilization.txt]
report_drc -file [file join $out drc.txt]
set bad [get_drc_violations -quiet -filter {SEVERITY == "Error" || SEVERITY == "Critical Warning"}]
if {[llength $bad]} { error "Unresolved DRC errors/critical warnings: $bad" }
write_checkpoint -force [file join $out implemented.dcp]
set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup] == 0 || [llength $hold] == 0} { error "Missing timing paths" }
if {[get_property SLACK $setup] < 0 || [get_property SLACK $hold] < 0} { error "Timing failed; not exporting firmware" }
write_bitstream -force [file join $out robot_base.bit]
file copy -force [file join $out robot_base.gen sources_1 bd base hw_handoff base.hwh] [file join $out robot_base.hwh]
puts "EXPORTED robot_base.bit/hwh. Board-level acceptance is still required."
