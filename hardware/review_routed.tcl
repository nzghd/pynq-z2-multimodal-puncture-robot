set here [file dirname [file normalize [info script]]]
set out [file join $here robot_build]
set_param general.maxThreads 4
open_checkpoint [file join $out implemented.dcp]
source [file join $here fix_video_timing.tcl]
report_timing_summary -file [file join $out timing_summary_reviewed.txt]
report_bus_skew -file [file join $out bus_skew.txt]
check_timing -verbose -file [file join $out check_timing.txt]
report_drc -file [file join $out drc_reviewed.txt]
report_clocks -file [file join $out clocks_reviewed.txt]
set bad [get_drc_violations -quiet -filter {SEVERITY == "Error" || SEVERITY == "Critical Warning"}]
if {[llength $bad]} { error "Unresolved DRC errors/critical warnings: $bad" }
set setup [get_timing_paths -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
if {[llength $setup] == 0 || [llength $hold] == 0} { error "Missing timing paths" }
if {[get_property SLACK $setup] < 0 || [get_property SLACK $hold] < 0} { error "Corrected timing failed" }
write_checkpoint -force [file join $out implemented_reviewed.dcp]
write_bitstream -force [file join $out robot_base.bit]
puts "ROBOT_TIMING_REVIEW_EXPORT_COMPLETE"
exit
