# Additional fail-low bias, not a substitute for external 10k pull-down resistors.
foreach index {0 10 11 12 13} {
    set_property PULLDOWN true [get_ports [format {arduino_gpio_tri_io[%d]} $index]]
}
