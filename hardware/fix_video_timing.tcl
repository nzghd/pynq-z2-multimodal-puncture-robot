# Correct two upstream video constraints for this actual base clock topology.
# HDMI-out SerialClk comes from axi_dynclk's MMCM -> BUFIO; PixelClk is the
# same MMCM clock divided by BUFR. SerialClk is NOT generated downstream from
# PixelClk. Replace the declaration at the same target by a 1:1 derivative
# of the actual BUFIO input, which inherits the MMCM's auto-derived clock.
set serial_name {base_i/video/hdmi_out/frontend/rgb2dvi_0/U0/SerialClk}
set buffer {base_i/video/hdmi_out/frontend/axi_dynclk/U0/BUFIO_inst}
set serial_in [get_pins $buffer/I]
set serial_out [get_pins $buffer/O]
if {[llength $serial_in] != 1 || [llength $serial_out] != 1} { error "Unexpected video clock topology" }
create_generated_clock -name $serial_name -source $serial_in -divide_by 1 $serial_out
# The upstream HDMI-input maximum 120 MHz was rounded to 8.334 ns, making its
# 5x MMCM VCO 599.952 MHz, below the 600 MHz minimum. Round in the conservative
# (slightly faster) direction; no hardware clock frequency is changed here.
create_clock -name hdmi_in_clk_p -period 8.333 [get_ports hdmi_in_clk_p]
