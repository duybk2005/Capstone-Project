# ==============================================================================
# ModelSim Regression Script: Week 4 Full-System Accelerator + SDRAM KV-Cache
# ==============================================================================
transcript on
onbreak {resume}
onerror {quit -code 1}

set ROOT_DIR "c:/Users/diego/OneDrive/Documents/STUDY_MATERIAL/Capstone"
set SYS_DIR  "$ROOT_DIR/Summary/week4/system"
set SIM_DIR  "E:/AI_local/Capstone/week4_sim"
set SDRAM_IP "E:/DOWNLOAD/Quartus/Capstone/test_mem/sdram_sys/simulation"

file mkdir $SIM_DIR
cd $SIM_DIR

if {![file exists "sdram_sys_new_sdram_controller_0_test_component.dat"]} {
    set fd [open "sdram_sys_new_sdram_controller_0_test_component.dat" "w"]
    puts $fd "@00000000 0000"
    close $fd
}

file copy -force "$SYS_DIR/rtl/sram_exp.mif" "$SIM_DIR/sram_exp.mif"

catch {quit -sim}
if {[file exists rtl_work]} {
    vdel -lib rtl_work -all
}
vlib rtl_work
vmap work rtl_work

if {[catch {vdir -lib altera_mf_ver}]} {
    vlib altera_mf_ver
    vmap altera_mf_ver altera_mf_ver
    vlog -work altera_mf_ver "E:/DOWNLOAD/Quartus/quartus/eda/sim_lib/altera_mf.v"
}

# 1. Compile Cyclone V Qsys SDRAM Controller + Partner SDRAM Chip
vlog -work work "$SDRAM_IP/submodules/altera_reset_controller.v"
vlog -work work "$SDRAM_IP/submodules/altera_reset_synchronizer.v"
vlog -work work "$SDRAM_IP/submodules/sdram_sys_new_sdram_controller_0.v"
vlog -work work "$SDRAM_IP/submodules/sdram_sys_new_sdram_controller_0_test_component.v"
vlog -work work "$SDRAM_IP/sdram_sys.v"

# 2. Compile On-Chip Memory IPs & SystemVerilog RTL
vlog     -work work "$SYS_DIR/rtl/SRAM_QK.v"
vlog     -work work "$SYS_DIR/rtl/SRAM_SPM.v"
vlog     -work work "$SYS_DIR/rtl/SRAM_OML.v"
vlog     -work work "$SYS_DIR/rtl/SRAM_EXP.v"
vlog -sv -work work "$SYS_DIR/rtl/pack_reg_16x8b.sv"
vlog -sv -work work "$SYS_DIR/rtl/pack_reg_8x16b.sv"
vlog -sv -work work "$SYS_DIR/rtl/in_place_buf_128b.sv"
vlog -sv -work work "$SYS_DIR/rtl/d_pack_16x24b.sv"
vlog -sv -work work "$SYS_DIR/rtl/recip_div_pipe.sv"
vlog -sv -work work "$SYS_DIR/rtl/dot_16x16.sv"
vlog -sv -work work "$SYS_DIR/rtl/online_softmax_ctrl.sv"
vlog -sv -work work "$SYS_DIR/rtl/core_online_softmax.sv"
vlog -sv -work work "$SYS_DIR/rtl/tile_dma_ctrl.sv"
vlog -sv -work work "$SYS_DIR/rtl/tile_dma_dp.sv"
vlog -sv -work work "$SYS_DIR/rtl/tile_dma_top.sv"
vlog -sv -work work "$SYS_DIR/rtl/v_transpose_16x64.sv"
vlog -sv -work work "$SYS_DIR/rtl/accel_ctrl.sv"
vlog -sv -work work "$SYS_DIR/rtl/accel_dp.sv"
vlog -sv -work work "$SYS_DIR/rtl/accel_top.sv"
vlog -sv -work work "$SYS_DIR/tb/tb_accel_system.sv"

# 3. Run Standalone Multi-Tile Regression
if {[batch_mode]} {
    vsim -novopt +BATCH -t 1ps -L altera_mf_ver -L lpm_ver -L sgate_ver -L altera_ver -L work work.tb_accel_system
    run -all
    quit -f
} else {
    vsim -novopt -t 1ps -L altera_mf_ver -L lpm_ver -L sgate_ver -L altera_ver -L work work.tb_accel_system
    do "$SYS_DIR/sim/wave.do"
    run -all
}
