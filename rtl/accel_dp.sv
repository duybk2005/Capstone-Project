// =============================================================================
// Module      : accel_dp
// Description : Top-Level System Orchestrator Datapath (Functional Block Flow)
//               Handles SDRAM KV-Cache Addressing (16 Heads x 1024 Tokens),
//               Tile Loop Counters (ing_base, r_start, c_start), SRAM/DMA
//               Routing, and Cycle/Bandwidth Hardware Performance Telemetry.
// =============================================================================
`timescale 1ns / 1ps

module accel_dp (
    input  logic         clk,
    input  logic         rst_n,

    // Host Configuration Inputs
    input  logic         decode_mode_in,
    input  logic         scale_en_in,
    input  logic [3:0]   head_id_in,
    input  logic [10:0]  past_len_in,
    input  logic [10:0]  new_len_in,

    // Control Enables & Mode Selects from accel_ctrl
    input  logic         en_latch_cfg,
    input  logic         en_next_ing,
    input  logic         en_qi_dir,
    input  logic         clr_qi_dir,
    input  logic         en_init_j,
    input  logic         en_next_j,
    input  logic         en_next_i,
    input  logic         en_v_flush,
    input  logic         clr_v_flush,
    input  logic         v_half_sel,
    input  logic [2:0]   dma_mode,

    // Status Flags to accel_ctrl
    output logic         cfg_decode,
    output logic         ing_last,
    output logic         qi_dir_done,
    output logic         v_flush_done,
    output logic         has_v1_half,
    output logic         j_last,
    output logic         i_last,

    // Host Input Buffer Interface (#1 cycle read latency)
    output logic         host_in_rden,
    output logic [1:0]   host_in_sel,
    output logic [11:0]  host_in_addr,
    input  logic [127:0] host_in_rdata,

    // Non-Intrusive Output Stream Monitor (tapped during STORE_OI)
    output logic         out_mon_vld,
    output logic [11:0]  out_mon_addr,
    output logic [127:0] out_mon_data,

    // Tile DMA Configuration & SRAM Mux Interface
    output logic [7:0]   dma_sram_base,
    output logic [24:0]  dma_dram_base,
    output logic [8:0]   dma_num_words,
    input  logic [7:0]   dma_sram_rdaddr,
    input  logic         dma_sram_rden,
    output logic [127:0] dma_sram_q,
    input  logic [7:0]   dma_sram_wraddr,
    input  logic         dma_sram_wren,
    input  logic [127:0] dma_sram_wdata,

    // Avalon-MM Bus Tap for Exact Physical Byte Counting
    input  logic         av_chipselect,
    input  logic         av_write_n,
    input  logic         av_waitrequest,
    input  logic         av_readdatavalid,

    // V_j Transpose Buffer Interface
    output logic         v_trans_wren,
    output logic [5:0]   v_trans_wraddr,
    output logic [127:0] v_trans_wdata,
    output logic [4:0]   v_trans_valid_rows,
    output logic [5:0]   v_trans_rdcol,
    input  logic [127:0] v_trans_rdata,

    // FlashAttention Core Configuration & Memory Port Interface
    output logic         core_decode_mode,
    output logic         core_scale_en,
    output logic         core_causal_en,
    output logic         core_first_tile,
    output logic [5:0]   core_q_len,
    output logic [5:0]   core_kv_len,
    output logic         core_qi_wren,
    output logic [6:0]   core_qi_addr,
    output logic [127:0] core_qi_wdata,
    output logic         core_vj_wren,
    output logic [6:0]   core_vj_addr,
    output logic [127:0] core_vj_wdata,
    output logic         core_oi_rden,
    output logic [6:0]   core_oi_addr,
    input  logic [127:0] core_oi_rdata,

    // SDRAM Clock Forward
    output logic         dram_clk_out,

    // Hardware Performance Telemetry Counters
    input  logic         perf_clr,
    input  logic         perf_en_total,
    input  logic         perf_en_kv_wr,
    input  logic         perf_en_dma_rd,
    input  logic         perf_en_o_wr,
    input  logic         perf_en_comp,
    output logic [31:0]  perf_total_cycles,
    output logic [31:0]  perf_kv_wr_cycles,
    output logic [31:0]  perf_dma_rd_cycles,
    output logic [31:0]  perf_o_wr_cycles,
    output logic [31:0]  perf_compute_cycles,
    output logic [31:0]  perf_sdram_rd_bytes,
    output logic [31:0]  perf_sdram_wr_bytes
);

    localparam logic [2:0] DMA_STAGE_Q  = 3'd0;
    localparam logic [2:0] DMA_APP_K    = 3'd1;
    localparam logic [2:0] DMA_APP_V    = 3'd2;
    localparam logic [2:0] DMA_LOAD_QI  = 3'd3;
    localparam logic [2:0] DMA_LOAD_KJ  = 3'd4;
    localparam logic [2:0] DMA_LOAD_V0  = 3'd5;
    localparam logic [2:0] DMA_LOAD_V1  = 3'd6;
    localparam logic [2:0] DMA_STORE_OI = 3'd7;

    localparam logic [1:0] REG_Q = 2'b00;
    localparam logic [1:0] REG_K = 2'b01;
    localparam logic [1:0] REG_V = 2'b10;
    localparam logic [1:0] REG_O = 2'b11;

    // =========================================================================
    // BLOCK 1: LATCHED COMMAND CONFIGURATION & TILE LOOP POINTERS
    // =========================================================================
    logic        dec_reg;
    logic        scale_reg;
    logic [3:0]  head_reg;
    logic [10:0] past_reg;
    logic [10:0] new_reg;

    logic [9:0]  ing_base, ing_base_w;
    logic [9:0]  r_start,  r_start_w;
    logic [9:0]  c_start,  c_start_w;

    logic [10:0] total_kv_w;
    logic [10:0] ing_rem_w, q_rem_w, kv_rem_w;
    logic [5:0]  ing_len_w, q_len_w, kv_len_w;
    logic [4:0]  v0_rows_w, v1_rows_w;
    logic [10:0] max_valid_col_w;

    always_comb begin
        dram_clk_out    = clk;
        cfg_decode      = dec_reg;
        core_decode_mode = dec_reg;
        core_scale_en   = scale_reg;

        total_kv_w      = past_reg + new_reg;
        ing_rem_w       = new_reg - {1'b0, ing_base};
        q_rem_w         = new_reg - {1'b0, r_start};
        kv_rem_w        = total_kv_w - {1'b0, c_start};

        ing_len_w       = (ing_rem_w >= 11'd32) ? 6'd32 : ing_rem_w[5:0];
        q_len_w         = dec_reg ? 6'd1 : ((q_rem_w >= 11'd32) ? 6'd32 : q_rem_w[5:0]);
        kv_len_w        = (kv_rem_w >= 11'd32) ? 6'd32 : kv_rem_w[5:0];

        v0_rows_w       = (kv_len_w >= 6'd16) ? 5'd16 : kv_len_w[4:0];
        v1_rows_w       = (kv_len_w >  6'd16) ? 5'(kv_len_w - 6'd16) : 5'd0;
        has_v1_half     = (kv_len_w >  6'd16);

        max_valid_col_w = dec_reg ? (total_kv_w - 11'd1) :
                                    (past_reg + {1'b0, r_start} + {5'd0, q_len_w} - 11'd1);

        ing_last        = (({1'b0, ing_base} + 11'd32) >= new_reg);
        j_last          = (({1'b0, c_start}  + 11'd32) >  max_valid_col_w);
        i_last          = dec_reg || (({1'b0, r_start} + 11'd32) >= new_reg);

        ing_base_w      = en_latch_cfg ? 10'd0 : (ing_base + 10'd32);
        r_start_w       = en_latch_cfg ? 10'd0 : (r_start  + 10'd32);
        c_start_w       = en_init_j    ? 10'd0 : (c_start  + 10'd32);

        core_q_len      = q_len_w;
        core_kv_len     = kv_len_w;
        core_first_tile = (c_start == 10'd0);
        core_causal_en  = (!dec_reg) && ({1'b0, c_start} == (past_reg + {1'b0, r_start}));
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dec_reg   <= 1'b0;
            scale_reg <= 1'b1;
            head_reg  <= 4'd0;
            past_reg  <= 11'd0;
            new_reg   <= 11'd1;
            ing_base  <= 10'd0;
            r_start   <= 10'd0;
            c_start   <= 10'd0;
        end else begin
            if (en_latch_cfg) begin
                dec_reg   <= decode_mode_in;
                scale_reg <= scale_en_in;
                head_reg  <= head_id_in;
                past_reg  <= past_len_in;
                new_reg   <= new_len_in;
            end
            if (en_latch_cfg || en_next_ing) ing_base <= ing_base_w;
            if (en_latch_cfg || en_next_i)   r_start  <= r_start_w;
            if (en_init_j    || en_next_j)   c_start  <= c_start_w;
        end
    end

    // =========================================================================
    // BLOCK 2: DIRECT Qi LOADER (DECODE 4-WORD FAST PATH) & V_j^T FLUSH COUNTER
    // =========================================================================
    logic [2:0] qi_dir_cnt, qi_dir_cnt_w;
    logic [5:0] v_col_cnt,  v_col_cnt_w;

    always_comb begin
        qi_dir_cnt_w = qi_dir_cnt + 3'd1;
        qi_dir_done  = (qi_dir_cnt == 3'd4);

        v_col_cnt_w  = v_col_cnt + 6'd1;
        v_flush_done = (v_col_cnt == 6'd63);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            qi_dir_cnt <= 3'd0;
            v_col_cnt  <= 6'd0;
        end else begin
            if (clr_qi_dir)     qi_dir_cnt <= 3'd0;
            else if (en_qi_dir) qi_dir_cnt <= qi_dir_cnt_w;

            if (clr_v_flush)     v_col_cnt <= 6'd0;
            else if (en_v_flush) v_col_cnt <= v_col_cnt_w;
        end
    end

    // =========================================================================
    // BLOCK 3: SDRAM ADDRESS GENERATOR & TILE DMA / SRAM ROUTING MUXES
    // =========================================================================
    logic [9:0] app_tok_idx_w;
    logic [9:0] v1_tok_idx_w;
    logic       store_rden_d1;
    logic [6:0] store_addr_d1;

    always_comb begin
        app_tok_idx_w = 10'(past_reg[9:0] + ing_base);
        v1_tok_idx_w  = c_start + 10'd16;

        dma_sram_base = 8'd0;
        dma_dram_base = 25'd0;
        dma_num_words = 9'd0;

        case (dma_mode)
            DMA_STAGE_Q: begin
                dma_dram_base = {4'd0, head_reg, REG_Q, ing_base, 5'd0};
                dma_num_words = {1'b0, ing_len_w, 2'b00};
            end
            DMA_APP_K: begin
                dma_dram_base = {4'd0, head_reg, REG_K, app_tok_idx_w, 5'd0};
                dma_num_words = {1'b0, ing_len_w, 2'b00};
            end
            DMA_APP_V: begin
                dma_dram_base = {4'd0, head_reg, REG_V, app_tok_idx_w, 5'd0};
                dma_num_words = {1'b0, ing_len_w, 2'b00};
            end
            DMA_LOAD_QI: begin
                dma_dram_base = {4'd0, head_reg, REG_Q, r_start, 5'd0};
                dma_num_words = {1'b0, q_len_w, 2'b00};
            end
            DMA_LOAD_KJ: begin
                dma_dram_base = {4'd0, head_reg, REG_K, c_start, 5'd0};
                dma_num_words = {1'b0, kv_len_w, 2'b00};
            end
            DMA_LOAD_V0: begin
                dma_dram_base = {4'd0, head_reg, REG_V, c_start, 5'd0};
                dma_num_words = {2'b00, v0_rows_w, 2'b00};
            end
            DMA_LOAD_V1: begin
                dma_dram_base = {4'd0, head_reg, REG_V, v1_tok_idx_w, 5'd0};
                dma_num_words = {2'b00, v1_rows_w, 2'b00};
            end
            DMA_STORE_OI: begin
                dma_dram_base = {4'd0, head_reg, REG_O, r_start, 5'd0};
                dma_num_words = {1'b0, q_len_w, 2'b00};
            end
            default: ;
        endcase

        // Host Input Read Routing (Decode direct Qi vs DMA Q/K/V staging)
        if (en_qi_dir) begin
            host_in_rden = (qi_dir_cnt <= 3'd3);
            host_in_sel  = 2'd0;
            host_in_addr = {10'd0, qi_dir_cnt[1:0]};
        end else begin
            host_in_rden = dma_sram_rden && ((dma_mode == DMA_STAGE_Q) ||
                                             (dma_mode == DMA_APP_K)   ||
                                             (dma_mode == DMA_APP_V));
            host_in_sel  = (dma_mode == DMA_APP_K) ? 2'd1 :
                           (dma_mode == DMA_APP_V) ? 2'd2 : 2'd0;
            host_in_addr = {ing_base[9:5], dma_sram_rdaddr[6:0]};
        end

        // Core Qi Write Port Routing
        if (en_qi_dir) begin
            core_qi_wren  = (qi_dir_cnt >= 3'd1);
            core_qi_addr  = {5'd0, 2'(qi_dir_cnt - 3'd1)};
            core_qi_wdata = host_in_rdata;
        end else begin
            core_qi_wren  = dma_sram_wren && (dma_mode == DMA_LOAD_QI);
            core_qi_addr  = dma_sram_wraddr[6:0];
            core_qi_wdata = dma_sram_wdata;
        end

        // V_j Transpose Buffer Routing
        v_trans_wren       = dma_sram_wren && ((dma_mode == DMA_LOAD_V0) || (dma_mode == DMA_LOAD_V1));
        v_trans_wraddr     = dma_sram_wraddr[5:0];
        v_trans_wdata      = dma_sram_wdata;
        v_trans_valid_rows = v_half_sel ? v1_rows_w : v0_rows_w;
        v_trans_rdcol      = v_col_cnt;

        // Core Kj / Vj^T Port B Write Routing
        if (en_v_flush) begin
            core_vj_wren  = 1'b1;
            core_vj_addr  = {v_col_cnt, v_half_sel};
            core_vj_wdata = v_trans_rdata;
        end else begin
            core_vj_wren  = dma_sram_wren && (dma_mode == DMA_LOAD_KJ);
            core_vj_addr  = dma_sram_wraddr[6:0];
            core_vj_wdata = dma_sram_wdata;
        end

        // Core O_i Readout -> Tile DMA Routing & Output Stream Tap
        core_oi_rden = dma_sram_rden && (dma_mode == DMA_STORE_OI);
        core_oi_addr = dma_sram_rdaddr[6:0];
        dma_sram_q   = (dma_mode == DMA_STORE_OI) ? core_oi_rdata : host_in_rdata;

        out_mon_vld  = store_rden_d1;
        out_mon_addr = {r_start[9:5], store_addr_d1};
        out_mon_data = core_oi_rdata;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            store_rden_d1 <= 1'b0;
            store_addr_d1 <= 7'd0;
        end else begin
            store_rden_d1 <= core_oi_rden;
            store_addr_d1 <= core_oi_addr;
        end
    end

    // =========================================================================
    // BLOCK 4: HARDWARE CYCLE & PHYSICAL AVALON-MM BANDWIDTH TELEMETRY
    // =========================================================================
    logic        av_wr_beat_w;
    logic [31:0] tot_cyc_w, kv_cyc_w, rd_cyc_w, owr_cyc_w, cmp_cyc_w;
    logic [31:0] rd_bytes_w, wr_bytes_w;

    always_comb begin
        av_wr_beat_w = av_chipselect && !av_write_n && !av_waitrequest;

        tot_cyc_w    = perf_total_cycles   + 32'd1;
        kv_cyc_w     = perf_kv_wr_cycles   + 32'd1;
        rd_cyc_w     = perf_dma_rd_cycles  + 32'd1;
        owr_cyc_w    = perf_o_wr_cycles    + 32'd1;
        cmp_cyc_w    = perf_compute_cycles + 32'd1;
        rd_bytes_w   = perf_sdram_rd_bytes + 32'd2;
        wr_bytes_w   = perf_sdram_wr_bytes + 32'd2;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_total_cycles   <= 32'd0;
            perf_kv_wr_cycles   <= 32'd0;
            perf_dma_rd_cycles  <= 32'd0;
            perf_o_wr_cycles    <= 32'd0;
            perf_compute_cycles <= 32'd0;
            perf_sdram_rd_bytes <= 32'd0;
            perf_sdram_wr_bytes <= 32'd0;
        end else if (perf_clr) begin
            perf_total_cycles   <= 32'd0;
            perf_kv_wr_cycles   <= 32'd0;
            perf_dma_rd_cycles  <= 32'd0;
            perf_o_wr_cycles    <= 32'd0;
            perf_compute_cycles <= 32'd0;
            perf_sdram_rd_bytes <= 32'd0;
            perf_sdram_wr_bytes <= 32'd0;
        end else begin
            if (perf_en_total)    perf_total_cycles   <= tot_cyc_w;
            if (perf_en_kv_wr)    perf_kv_wr_cycles   <= kv_cyc_w;
            if (perf_en_dma_rd)   perf_dma_rd_cycles  <= rd_cyc_w;
            if (perf_en_o_wr)     perf_o_wr_cycles    <= owr_cyc_w;
            if (perf_en_comp)     perf_compute_cycles <= cmp_cyc_w;
            if (av_readdatavalid) perf_sdram_rd_bytes <= rd_bytes_w;
            if (av_wr_beat_w)     perf_sdram_wr_bytes <= wr_bytes_w;
        end
    end

endmodule
