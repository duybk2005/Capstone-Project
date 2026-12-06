# ==============================================================================
# 3-Color Grouped Waveform Setup (quartus-modelsim standard)
# ==============================================================================
onerror {resume}
quietly WaveActivateNextPane {} 0

add wave -noupdate -divider {GROUP 1: TB DRIVEN & MONITORS (ORANGE)}
add wave -noupdate -color Orange -radix binary   /tb_accel_system/clk
add wave -noupdate -color Orange -radix binary   /tb_accel_system/rst_n
add wave -noupdate -color Orange -radix binary   /tb_accel_system/accel_start
add wave -noupdate -color Orange -radix binary   /tb_accel_system/decode_mode
add wave -noupdate -color Orange -radix binary   /tb_accel_system/scale_en
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/head_id
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/past_len
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/new_len
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/tb_head_mon
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/tb_row_mon
add wave -noupdate -color Orange -radix hex      /tb_accel_system/gold_o_pack_mon
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/total_sdram_checked
add wave -noupdate -color Orange -radix unsigned /tb_accel_system/total_errors

add wave -noupdate -divider {GROUP 2: SYSTEM & CORE FSM CONTROL (RED)}
add wave -noupdate -color Red /tb_accel_system/u_dut/u_ctrl/state
add wave -noupdate -color Red /tb_accel_system/u_dut/u_dma/u_ctrl/state
add wave -noupdate -color Red /tb_accel_system/u_dut/u_core/u_ctrl/state
add wave -noupdate -color Red /tb_accel_system/u_dut/u_core/u_ctrl/state_s2
add wave -noupdate -color Red /tb_accel_system/u_dut/u_core/u_ctrl/state_s3
add wave -noupdate -color Red /tb_accel_system/u_dut/u_core/u_ctrl/state_s4
add wave -noupdate -color Red -radix binary /tb_accel_system/accel_busy
add wave -noupdate -color Red -radix binary /tb_accel_system/accel_done
add wave -noupdate -color Red -radix binary /tb_accel_system/u_dut/core_causal_en
add wave -noupdate -color Red -radix binary /tb_accel_system/u_dut/core_first_tile
add wave -noupdate -color Red -radix binary /tb_accel_system/u_dut/core_s1_done
add wave -noupdate -color Red -radix binary /tb_accel_system/u_dut/core_all_done

add wave -noupdate -divider {GROUP 3: DATAPATH, SDRAM BUS & TELEMETRY (DODGERBLUE)}
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/u_dut/u_dp/r_start
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/u_dut/u_dp/c_start
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/u_dut/core_q_len
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/u_dut/core_kv_len
add wave -noupdate -color DodgerBlue -radix hex      /tb_accel_system/u_dut/av_addr
add wave -noupdate -color DodgerBlue -radix binary   /tb_accel_system/u_dut/av_read_n
add wave -noupdate -color DodgerBlue -radix binary   /tb_accel_system/u_dut/av_write_n
add wave -noupdate -color DodgerBlue -radix binary   /tb_accel_system/u_dut/av_waitrequest
add wave -noupdate -color DodgerBlue -radix binary   /tb_accel_system/u_dut/av_readdatavalid
add wave -noupdate -color DodgerBlue -radix hex      /tb_accel_system/out_mon_data
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/perf_total_cycles
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/perf_sdram_rd_bytes
add wave -noupdate -color DodgerBlue -radix unsigned /tb_accel_system/perf_sdram_wr_bytes

TreeUpdate [SetDefaultTree]
configure wave -namecolwidth 260
configure wave -valuecolwidth 180
update
WaveRestoreZoom {0 ps} {200 us}
