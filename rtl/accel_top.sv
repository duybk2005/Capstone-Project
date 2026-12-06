// =============================================================================
// Module      : accel_top
// Description : Top-Level Tiny-Transformer Attention & KV-Cache Accelerator
//               Pure Structural Port-Mapping Wrapper (Zero Logic Gates/Assigns)
//               Integrates:
//                 1. u_ctrl    (accel_ctrl: System 3-Block FSM)
//                 2. u_dp      (accel_dp: KV-Cache Addr Gen, Muxes & Telemetry)
//                 3. u_v_trans (v_transpose_16x64: Hardware MLAB V_j^T Unit)
//                 4. u_core    (core_online_softmax: <= 8 KB M10K Tiled Core)
//                 5. u_dma     (tile_dma_top: 128b SRAM <-> 16b Avalon-MM DMA)
//                 6. u_sdram   (sdram_sys: Cyclone V Off-Chip SDRAM Controller)
// =============================================================================
`timescale 1ns / 1ps

module accel_top (
    input  logic         clk,
    input  logic         rst_n,

    // System Command & Configuration Interface
    input  logic         accel_start,
    input  logic         decode_mode,
    input  logic         scale_en,
    input  logic [3:0]   head_id,
    input  logic [10:0]  past_len,
    input  logic [10:0]  new_len,
    output logic         accel_busy,
    output logic         accel_done,

    // Host Input Buffer Read Port (#1 cycle read latency, 128-bit)
    output logic         host_in_rden,
    output logic [1:0]   host_in_sel,
    output logic [11:0]  host_in_addr,
    input  logic [127:0] host_in_rdata,

    // Non-Intrusive Output Stream Tap (O_i words written to SDRAM)
    output logic         out_mon_vld,
    output logic [11:0]  out_mon_addr,
    output logic [127:0] out_mon_data,

    // Hardware Performance Telemetry Counters
    output logic [31:0]  perf_total_cycles,
    output logic [31:0]  perf_kv_wr_cycles,
    output logic [31:0]  perf_dma_rd_cycles,
    output logic [31:0]  perf_o_wr_cycles,
    output logic [31:0]  perf_compute_cycles,
    output logic [31:0]  perf_sdram_rd_bytes,
    output logic [31:0]  perf_sdram_wr_bytes,

    // Off-Chip SDRAM Physical Conduit Pins (DE10-Standard 64 MB SDRAM)
    output logic [12:0]  DRAM_ADDR,
    output logic [1:0]   DRAM_BA,
    output logic         DRAM_CAS_N,
    output logic         DRAM_CKE,
    output logic         DRAM_CS_N,
    inout  wire  [15:0]  DRAM_DQ,
    output logic [1:0]   DRAM_DQM,
    output logic         DRAM_RAS_N,
    output logic         DRAM_WE_N,
    output logic         DRAM_CLK
);

    // Internal Control <-> Datapath Wires
    logic         cfg_decode;
    logic         ing_last;
    logic         qi_dir_done;
    logic         v_flush_done;
    logic         has_v1_half;
    logic         j_last;
    logic         i_last;

    logic         en_latch_cfg;
    logic         en_next_ing;
    logic         en_qi_dir;
    logic         clr_qi_dir;
    logic         en_init_j;
    logic         en_next_j;
    logic         en_next_i;
    logic         en_v_flush;
    logic         clr_v_flush;
    logic         v_half_sel;

    logic         perf_clr;
    logic         perf_en_total;
    logic         perf_en_kv_wr;
    logic         perf_en_dma_rd;
    logic         perf_en_o_wr;
    logic         perf_en_comp;

    // Tile DMA Interconnect Wires
    logic         dma_start;
    logic         dma_dir;
    logic [2:0]   dma_mode;
    logic [7:0]   dma_sram_base;
    logic [24:0]  dma_dram_base;
    logic [8:0]   dma_num_words;
    logic         dma_busy;
    logic         dma_done;
    logic [31:0]  dma_total_cycles;
    logic [15:0]  dma_first_lat;
    logic [7:0]   dma_sram_rdaddr;
    logic         dma_sram_rden;
    logic [127:0] dma_sram_q;
    logic [7:0]   dma_sram_wraddr;
    logic         dma_sram_wren;
    logic [127:0] dma_sram_wdata;

    // Avalon-MM Interconnect Wires (DMA <-> SDRAM Controller)
    logic [24:0]  av_addr;
    logic [1:0]   av_byteenable_n;
    logic         av_chipselect;
    logic [15:0]  av_writedata;
    logic         av_read_n;
    logic         av_write_n;
    logic [15:0]  av_readdata;
    logic         av_readdatavalid;
    logic         av_waitrequest;

    // V_j Transpose Buffer Interconnect Wires
    logic         v_trans_wren;
    logic [5:0]   v_trans_wraddr;
    logic [127:0] v_trans_wdata;
    logic [4:0]   v_trans_valid_rows;
    logic [5:0]   v_trans_rdcol;
    logic [127:0] v_trans_rdata;

    // FlashAttention Core Interconnect Wires
    logic         core_start;
    logic         core_tile_req;
    logic         core_vj_rdy;
    logic         core_decode_mode;
    logic         core_scale_en;
    logic         core_causal_en;
    logic         core_first_tile;
    logic [5:0]   core_q_len;
    logic [5:0]   core_kv_len;
    logic         core_qi_wren;
    logic [6:0]   core_qi_addr;
    logic [127:0] core_qi_wdata;
    logic         core_vj_wren;
    logic [6:0]   core_vj_addr;
    logic [127:0] core_vj_wdata;
    logic         core_oi_rden;
    logic [6:0]   core_oi_addr;
    logic [127:0] core_oi_rdata;
    logic         core_s1_done;
    logic         core_all_done;

    // Unused Core Stream Wires
    logic              unused_s_vld, unused_m_vld, unused_p_vld, unused_l_vld;
    logic              unused_s3m_vld, unused_s3l_vld, unused_ri_vld, unused_o_vld;
    logic signed [7:0] unused_s_ij, unused_m_ij, unused_m_new, unused_o_new;
    logic [7:0]        unused_p_ij, unused_e1, unused_e2;
    logic [12:0]       unused_l_ij;
    logic [15:0]       unused_l_new, unused_ri;

    accel_ctrl u_ctrl (
        .clk            (clk),
        .rst_n          (rst_n),
        .accel_start    (accel_start),
        .accel_busy     (accel_busy),
        .accel_done     (accel_done),
        .cfg_decode     (cfg_decode),
        .ing_last       (ing_last),
        .qi_dir_done    (qi_dir_done),
        .dma_done       (dma_done),
        .core_s1_done   (core_s1_done),
        .core_all_done  (core_all_done),
        .v_flush_done   (v_flush_done),
        .has_v1_half    (has_v1_half),
        .j_last         (j_last),
        .i_last         (i_last),
        .en_latch_cfg   (en_latch_cfg),
        .en_next_ing    (en_next_ing),
        .en_qi_dir      (en_qi_dir),
        .clr_qi_dir     (clr_qi_dir),
        .en_init_j      (en_init_j),
        .en_next_j      (en_next_j),
        .en_next_i      (en_next_i),
        .en_v_flush     (en_v_flush),
        .clr_v_flush    (clr_v_flush),
        .v_half_sel     (v_half_sel),
        .dma_start      (dma_start),
        .dma_dir        (dma_dir),
        .dma_mode       (dma_mode),
        .core_start     (core_start),
        .core_tile_req  (core_tile_req),
        .core_vj_rdy    (core_vj_rdy),
        .perf_clr       (perf_clr),
        .perf_en_total  (perf_en_total),
        .perf_en_kv_wr  (perf_en_kv_wr),
        .perf_en_dma_rd (perf_en_dma_rd),
        .perf_en_o_wr   (perf_en_o_wr),
        .perf_en_comp   (perf_en_comp)
    );

    accel_dp u_dp (
        .clk                 (clk),
        .rst_n               (rst_n),
        .decode_mode_in      (decode_mode),
        .scale_en_in         (scale_en),
        .head_id_in          (head_id),
        .past_len_in         (past_len),
        .new_len_in          (new_len),
        .en_latch_cfg        (en_latch_cfg),
        .en_next_ing         (en_next_ing),
        .en_qi_dir           (en_qi_dir),
        .clr_qi_dir          (clr_qi_dir),
        .en_init_j           (en_init_j),
        .en_next_j           (en_next_j),
        .en_next_i           (en_next_i),
        .en_v_flush          (en_v_flush),
        .clr_v_flush         (clr_v_flush),
        .v_half_sel          (v_half_sel),
        .dma_mode            (dma_mode),
        .cfg_decode          (cfg_decode),
        .ing_last            (ing_last),
        .qi_dir_done         (qi_dir_done),
        .v_flush_done        (v_flush_done),
        .has_v1_half         (has_v1_half),
        .j_last              (j_last),
        .i_last              (i_last),
        .host_in_rden        (host_in_rden),
        .host_in_sel         (host_in_sel),
        .host_in_addr        (host_in_addr),
        .host_in_rdata       (host_in_rdata),
        .out_mon_vld         (out_mon_vld),
        .out_mon_addr        (out_mon_addr),
        .out_mon_data        (out_mon_data),
        .dma_sram_base       (dma_sram_base),
        .dma_dram_base       (dma_dram_base),
        .dma_num_words       (dma_num_words),
        .dma_sram_rdaddr     (dma_sram_rdaddr),
        .dma_sram_rden       (dma_sram_rden),
        .dma_sram_q          (dma_sram_q),
        .dma_sram_wraddr     (dma_sram_wraddr),
        .dma_sram_wren       (dma_sram_wren),
        .dma_sram_wdata      (dma_sram_wdata),
        .av_chipselect       (av_chipselect),
        .av_write_n          (av_write_n),
        .av_waitrequest      (av_waitrequest),
        .av_readdatavalid    (av_readdatavalid),
        .v_trans_wren        (v_trans_wren),
        .v_trans_wraddr      (v_trans_wraddr),
        .v_trans_wdata       (v_trans_wdata),
        .v_trans_valid_rows  (v_trans_valid_rows),
        .v_trans_rdcol       (v_trans_rdcol),
        .v_trans_rdata       (v_trans_rdata),
        .core_decode_mode    (core_decode_mode),
        .core_scale_en       (core_scale_en),
        .core_causal_en      (core_causal_en),
        .core_first_tile     (core_first_tile),
        .core_q_len          (core_q_len),
        .core_kv_len         (core_kv_len),
        .core_qi_wren        (core_qi_wren),
        .core_qi_addr        (core_qi_addr),
        .core_qi_wdata       (core_qi_wdata),
        .core_vj_wren        (core_vj_wren),
        .core_vj_addr        (core_vj_addr),
        .core_vj_wdata       (core_vj_wdata),
        .core_oi_rden        (core_oi_rden),
        .core_oi_addr        (core_oi_addr),
        .core_oi_rdata       (core_oi_rdata),
        .dram_clk_out        (DRAM_CLK),
        .perf_clr            (perf_clr),
        .perf_en_total       (perf_en_total),
        .perf_en_kv_wr       (perf_en_kv_wr),
        .perf_en_dma_rd      (perf_en_dma_rd),
        .perf_en_o_wr        (perf_en_o_wr),
        .perf_en_comp        (perf_en_comp),
        .perf_total_cycles   (perf_total_cycles),
        .perf_kv_wr_cycles   (perf_kv_wr_cycles),
        .perf_dma_rd_cycles  (perf_dma_rd_cycles),
        .perf_o_wr_cycles    (perf_o_wr_cycles),
        .perf_compute_cycles (perf_compute_cycles),
        .perf_sdram_rd_bytes (perf_sdram_rd_bytes),
        .perf_sdram_wr_bytes (perf_sdram_wr_bytes)
    );

    v_transpose_16x64 u_v_trans (
        .clk        (clk),
        .wr_en      (v_trans_wren),
        .wr_addr    (v_trans_wraddr),
        .wr_data    (v_trans_wdata),
        .valid_rows (v_trans_valid_rows),
        .rd_col     (v_trans_rdcol),
        .rd_data    (v_trans_rdata)
    );

    core_online_softmax u_core (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (core_start),
        .tile_req     (core_tile_req),
        .decode_mode  (core_decode_mode),
        .scale_en     (core_scale_en),
        .causal_en    (core_causal_en),
        .first_tile   (core_first_tile),
        .q_len        (core_q_len),
        .kv_len       (core_kv_len),
        .qi_wren      (core_qi_wren),
        .qi_addr      (core_qi_addr),
        .qi_wdata     (core_qi_wdata),
        .vj_wren      (core_vj_wren),
        .vj_addr      (core_vj_addr),
        .vj_wdata     (core_vj_wdata),
        .vj_rdy       (core_vj_rdy),
        .oi_rden      (core_oi_rden),
        .oi_addr      (core_oi_addr),
        .oi_rdata     (core_oi_rdata),
        .s1_k_done    (core_s1_done),
        .all_done     (core_all_done),
        .s_vld_out    (unused_s_vld),
        .m_vld_out    (unused_m_vld),
        .p_vld_out    (unused_p_vld),
        .l_vld_out    (unused_l_vld),
        .s3_m_vld_out (unused_s3m_vld),
        .s3_l_vld_out (unused_s3l_vld),
        .ri_vld_out   (unused_ri_vld),
        .o_vld_out    (unused_o_vld),
        .s_ij_mask    (unused_s_ij),
        .m_ij         (unused_m_ij),
        .p_ij         (unused_p_ij),
        .l_ij         (unused_l_ij),
        .m_i_new      (unused_m_new),
        .l_i_new      (unused_l_new),
        .e1           (unused_e1),
        .e2           (unused_e2),
        .R_i          (unused_ri),
        .o_i_new      (unused_o_new)
    );

    tile_dma_top u_dma (
        .clk                (clk),
        .rst_n              (rst_n),
        .start              (dma_start),
        .dir                (dma_dir),
        .sram_base_addr     (dma_sram_base),
        .dram_base_addr     (dma_dram_base),
        .num_words          (dma_num_words),
        .busy               (dma_busy),
        .done               (dma_done),
        .total_cycles       (dma_total_cycles),
        .first_data_latency (dma_first_lat),
        .sram_rdaddr        (dma_sram_rdaddr),
        .sram_rden          (dma_sram_rden),
        .sram_q             (dma_sram_q),
        .sram_wraddr        (dma_sram_wraddr),
        .sram_wren          (dma_sram_wren),
        .sram_wdata         (dma_sram_wdata),
        .av_addr            (av_addr),
        .av_byteenable_n    (av_byteenable_n),
        .av_chipselect      (av_chipselect),
        .av_writedata       (av_writedata),
        .av_read_n          (av_read_n),
        .av_write_n         (av_write_n),
        .av_readdata        (av_readdata),
        .av_readdatavalid   (av_readdatavalid),
        .av_waitrequest     (av_waitrequest)
    );

    sdram_sys u_sdram (
        .clk_clk                (clk),
        .reset_reset_n          (rst_n),
        .sdram_s1_address       (av_addr),
        .sdram_s1_byteenable_n  (av_byteenable_n),
        .sdram_s1_chipselect    (av_chipselect),
        .sdram_s1_writedata     (av_writedata),
        .sdram_s1_read_n        (av_read_n),
        .sdram_s1_write_n       (av_write_n),
        .sdram_s1_readdata      (av_readdata),
        .sdram_s1_readdatavalid (av_readdatavalid),
        .sdram_s1_waitrequest   (av_waitrequest),
        .sdram_wire_addr        (DRAM_ADDR),
        .sdram_wire_ba          (DRAM_BA),
        .sdram_wire_cas_n       (DRAM_CAS_N),
        .sdram_wire_cke         (DRAM_CKE),
        .sdram_wire_cs_n        (DRAM_CS_N),
        .sdram_wire_dq          (DRAM_DQ),
        .sdram_wire_dqm         (DRAM_DQM),
        .sdram_wire_ras_n       (DRAM_RAS_N),
        .sdram_wire_we_n        (DRAM_WE_N)
    );

endmodule
