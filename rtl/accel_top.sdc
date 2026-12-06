# =============================================================================
# Timing Constraints: accel_top (DE10-Standard Cyclone V @ 100 MHz)
# =============================================================================
create_clock -name clk -period 10.000 [get_ports {clk}]
derive_pll_clocks
derive_clock_uncertainty
set_false_path -from [get_ports {rst_n}] -to [all_registers]
