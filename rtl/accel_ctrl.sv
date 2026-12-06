// =============================================================================
// Module      : accel_ctrl
// Description : Top-Level System Orchestrator Control Path (Pure 3-Block FSM)
//               Coordinates:
//                 1. Prefill Q Staging & Prefill/Decode KV-Cache Append to SDRAM
//                 2. Outer Loop i (Qi Load: Direct in Decode, SDRAM DMA in Prefill)
//                 3. Inner Loop j (Kj DMA -> Core Stage 1 -> Overlapped Vj^T
//                    Half-0/Half-1 DMA + Transpose -> Core Stage 4)
//                 4. Final O_i Tile DMA Writeback to SDRAM
// =============================================================================
`timescale 1ns / 1ps

module accel_ctrl (
    input  logic       clk,
    input  logic       rst_n,

    // Host Handshake
    input  logic       accel_start,
    output logic       accel_busy,
    output logic       accel_done,

    // Status Flags from Datapath / Submodules
    input  logic       cfg_decode,
    input  logic       ing_last,
    input  logic       qi_dir_done,
    input  logic       dma_done,
    input  logic       core_s1_done,
    input  logic       core_all_done,
    input  logic       v_flush_done,
    input  logic       has_v1_half,
    input  logic       j_last,
    input  logic       i_last,

    // Control Enables & Mode Selects to Datapath
    output logic       en_latch_cfg,
    output logic       en_next_ing,
    output logic       en_qi_dir,
    output logic       clr_qi_dir,
    output logic       en_init_j,
    output logic       en_next_j,
    output logic       en_next_i,
    output logic       en_v_flush,
    output logic       clr_v_flush,
    output logic       v_half_sel,

    // Tile DMA Command Controls
    output logic       dma_start,
    output logic       dma_dir,
    output logic [2:0] dma_mode,

    // FlashAttention Core Handshake Controls
    output logic       core_start,
    output logic       core_tile_req,
    output logic       core_vj_rdy,

    // Hardware Performance Counter Enables
    output logic       perf_clr,
    output logic       perf_en_total,
    output logic       perf_en_kv_wr,
    output logic       perf_en_dma_rd,
    output logic       perf_en_o_wr,
    output logic       perf_en_comp
);

    // =========================================================================
    // 1. STATE DECLARATION (AUTO LOCAL ENUM — NO EXPLICIT BIT-WIDTH)
    // =========================================================================
    typedef enum {
        ST_IDLE,
        ST_STAGE_Q_REQ,
        ST_STAGE_Q_WAIT,
        ST_APP_K_REQ,
        ST_APP_K_WAIT,
        ST_APP_V_REQ,
        ST_APP_V_WAIT,
        ST_NEXT_ING,
        ST_LOAD_QI_DIR,
        ST_LOAD_QI_REQ,
        ST_LOAD_QI_WAIT,
        ST_LOAD_KJ_REQ,
        ST_LOAD_KJ_WAIT,
        ST_RUN_S1,
        ST_LOAD_V0_REQ,
        ST_LOAD_V0_WAIT,
        ST_FLUSH_V0,
        ST_LOAD_V1_REQ,
        ST_LOAD_V1_WAIT,
        ST_FLUSH_V1,
        ST_WAIT_S4,
        ST_NEXT_J,
        ST_STORE_OI_REQ,
        ST_STORE_OI_WAIT,
        ST_NEXT_I,
        ST_DONE
    } state_t;

    state_t state, next_state;

    // DMA Mode Constants (Decoded in accel_dp)
    localparam logic [2:0] DMA_STAGE_Q  = 3'd0;
    localparam logic [2:0] DMA_APP_K    = 3'd1;
    localparam logic [2:0] DMA_APP_V    = 3'd2;
    localparam logic [2:0] DMA_LOAD_QI  = 3'd3;
    localparam logic [2:0] DMA_LOAD_KJ  = 3'd4;
    localparam logic [2:0] DMA_LOAD_V0  = 3'd5;
    localparam logic [2:0] DMA_LOAD_V1  = 3'd6;
    localparam logic [2:0] DMA_STORE_OI = 3'd7;

    // =========================================================================
    // 2. BLOCK 1 — STATE REGISTER (ALWAYS_FF)
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= ST_IDLE;
        else        state <= next_state;
    end

    // =========================================================================
    // 3. BLOCK 2 — NEXT-STATE COMBINATIONAL LOGIC (ALWAYS_COMB #1)
    // =========================================================================
    always_comb begin
        next_state = state;

        case (state)
            ST_IDLE: begin
                if (accel_start)
                    next_state = ST_APP_K_REQ;
            end

            ST_APP_K_REQ:   next_state = ST_APP_K_WAIT;
            ST_APP_K_WAIT: begin
                if (dma_done)
                    next_state = ST_APP_V_REQ;
            end

            ST_APP_V_REQ:   next_state = ST_APP_V_WAIT;
            ST_APP_V_WAIT: begin
                if (dma_done) begin
                    if (cfg_decode) next_state = ST_LOAD_QI_DIR;
                    else            next_state = ST_STAGE_Q_REQ;
                end
            end

            ST_STAGE_Q_REQ: next_state = ST_STAGE_Q_WAIT;
            ST_STAGE_Q_WAIT: begin
                if (dma_done)
                    next_state = ST_NEXT_ING;
            end

            ST_NEXT_ING: begin
                if (ing_last) next_state = ST_LOAD_QI_REQ;
                else          next_state = ST_APP_K_REQ;
            end

            ST_LOAD_QI_DIR: begin
                if (qi_dir_done)
                    next_state = ST_LOAD_KJ_REQ;
            end

            ST_LOAD_QI_REQ: next_state = ST_LOAD_QI_WAIT;
            ST_LOAD_QI_WAIT: begin
                if (dma_done)
                    next_state = ST_LOAD_KJ_REQ;
            end

            ST_LOAD_KJ_REQ: next_state = ST_LOAD_KJ_WAIT;
            ST_LOAD_KJ_WAIT: begin
                if (dma_done)
                    next_state = ST_RUN_S1;
            end

            ST_RUN_S1: begin
                if (core_s1_done)
                    next_state = ST_LOAD_V0_REQ;
            end

            ST_LOAD_V0_REQ: next_state = ST_LOAD_V0_WAIT;
            ST_LOAD_V0_WAIT: begin
                if (dma_done)
                    next_state = ST_FLUSH_V0;
            end

            ST_FLUSH_V0: begin
                if (v_flush_done) begin
                    if (has_v1_half) next_state = ST_LOAD_V1_REQ;
                    else             next_state = ST_WAIT_S4;
                end
            end

            ST_LOAD_V1_REQ: next_state = ST_LOAD_V1_WAIT;
            ST_LOAD_V1_WAIT: begin
                if (dma_done)
                    next_state = ST_FLUSH_V1;
            end

            ST_FLUSH_V1: begin
                if (v_flush_done)
                    next_state = ST_WAIT_S4;
            end

            ST_WAIT_S4: begin
                if (core_all_done)
                    next_state = ST_NEXT_J;
            end

            ST_NEXT_J: begin
                if (j_last) next_state = ST_STORE_OI_REQ;
                else        next_state = ST_LOAD_KJ_REQ;
            end

            ST_STORE_OI_REQ: next_state = ST_STORE_OI_WAIT;
            ST_STORE_OI_WAIT: begin
                if (dma_done)
                    next_state = ST_NEXT_I;
            end

            ST_NEXT_I: begin
                if (i_last) next_state = ST_DONE;
                else        next_state = ST_LOAD_QI_REQ;
            end

            ST_DONE: begin
                if (!accel_start)
                    next_state = ST_IDLE;
            end

            default: next_state = ST_IDLE;
        endcase
    end

    // =========================================================================
    // 4. BLOCK 3 — OUTPUT CONTROL COMBINATIONAL DECODE (ALWAYS_COMB #2)
    // =========================================================================
    always_comb begin
        accel_busy     = 1'b1;
        accel_done     = 1'b0;

        en_latch_cfg   = 1'b0;
        en_next_ing    = 1'b0;
        en_qi_dir      = 1'b0;
        clr_qi_dir     = 1'b0;
        en_init_j      = 1'b0;
        en_next_j      = 1'b0;
        en_next_i      = 1'b0;
        en_v_flush     = 1'b0;
        clr_v_flush    = 1'b0;
        v_half_sel     = 1'b0;

        dma_start      = 1'b0;
        dma_dir        = 1'b0;
        dma_mode       = DMA_STAGE_Q;

        core_start     = 1'b0;
        core_tile_req  = 1'b0;
        core_vj_rdy    = 1'b0;

        perf_clr       = 1'b0;
        perf_en_total  = 1'b1;
        perf_en_kv_wr  = 1'b0;
        perf_en_dma_rd = 1'b0;
        perf_en_o_wr   = 1'b0;
        perf_en_comp   = 1'b0;

        case (state)
            ST_IDLE: begin
                accel_busy    = 1'b0;
                perf_en_total = 1'b0;
                clr_qi_dir    = 1'b1;
                clr_v_flush   = 1'b1;
                if (accel_start) begin
                    en_latch_cfg = 1'b1;
                    perf_clr     = 1'b1;
                end
            end

            ST_APP_K_REQ: begin
                dma_start     = 1'b1;
                dma_dir       = 1'b0;
                dma_mode      = DMA_APP_K;
                perf_en_kv_wr = 1'b1;
            end
            ST_APP_K_WAIT: begin
                dma_dir       = 1'b0;
                dma_mode      = DMA_APP_K;
                perf_en_kv_wr = 1'b1;
            end

            ST_APP_V_REQ: begin
                dma_start     = 1'b1;
                dma_dir       = 1'b0;
                dma_mode      = DMA_APP_V;
                perf_en_kv_wr = 1'b1;
                clr_qi_dir    = 1'b1;
            end
            ST_APP_V_WAIT: begin
                dma_dir       = 1'b0;
                dma_mode      = DMA_APP_V;
                perf_en_kv_wr = 1'b1;
                clr_qi_dir    = 1'b1;
            end

            ST_STAGE_Q_REQ: begin
                dma_start     = 1'b1;
                dma_dir       = 1'b0;
                dma_mode      = DMA_STAGE_Q;
                perf_en_kv_wr = 1'b1;
            end
            ST_STAGE_Q_WAIT: begin
                dma_dir       = 1'b0;
                dma_mode      = DMA_STAGE_Q;
                perf_en_kv_wr = 1'b1;
            end

            ST_NEXT_ING: begin
                if (!ing_last) en_next_ing = 1'b1;
            end

            ST_LOAD_QI_DIR: begin
                en_qi_dir = 1'b1;
                en_init_j = qi_dir_done;
            end

            ST_LOAD_QI_REQ: begin
                dma_start      = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_QI;
                perf_en_dma_rd = 1'b1;
            end
            ST_LOAD_QI_WAIT: begin
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_QI;
                perf_en_dma_rd = 1'b1;
                en_init_j      = dma_done;
            end

            ST_LOAD_KJ_REQ: begin
                dma_start      = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_KJ;
                perf_en_dma_rd = 1'b1;
            end
            ST_LOAD_KJ_WAIT: begin
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_KJ;
                perf_en_dma_rd = 1'b1;
            end

            ST_RUN_S1: begin
                core_start    = 1'b1;
                core_tile_req = 1'b1;
                perf_en_comp  = 1'b1;
            end

            ST_LOAD_V0_REQ: begin
                core_start     = 1'b1;
                core_tile_req  = 1'b1;
                dma_start      = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_V0;
                clr_v_flush    = 1'b1;
                perf_en_dma_rd = 1'b1;
            end
            ST_LOAD_V0_WAIT: begin
                core_start     = 1'b1;
                core_tile_req  = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_V0;
                clr_v_flush    = 1'b1;
                perf_en_dma_rd = 1'b1;
            end

            ST_FLUSH_V0: begin
                core_start    = 1'b1;
                core_tile_req = 1'b1;
                en_v_flush    = 1'b1;
                v_half_sel    = 1'b0;
                perf_en_comp  = 1'b1;
            end

            ST_LOAD_V1_REQ: begin
                core_start     = 1'b1;
                core_tile_req  = 1'b1;
                dma_start      = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_V1;
                v_half_sel     = 1'b1;
                clr_v_flush    = 1'b1;
                perf_en_dma_rd = 1'b1;
            end
            ST_LOAD_V1_WAIT: begin
                core_start     = 1'b1;
                core_tile_req  = 1'b1;
                dma_dir        = 1'b1;
                dma_mode       = DMA_LOAD_V1;
                v_half_sel     = 1'b1;
                clr_v_flush    = 1'b1;
                perf_en_dma_rd = 1'b1;
            end

            ST_FLUSH_V1: begin
                core_start    = 1'b1;
                core_tile_req = 1'b1;
                en_v_flush    = 1'b1;
                v_half_sel    = 1'b1;
                perf_en_comp  = 1'b1;
            end

            ST_WAIT_S4: begin
                core_start    = 1'b1;
                core_tile_req = 1'b1;
                core_vj_rdy   = 1'b1;
                perf_en_comp  = 1'b1;
            end

            ST_NEXT_J: begin
                if (!j_last) en_next_j = 1'b1;
            end

            ST_STORE_OI_REQ: begin
                dma_start    = 1'b1;
                dma_dir      = 1'b0;
                dma_mode     = DMA_STORE_OI;
                perf_en_o_wr = 1'b1;
            end
            ST_STORE_OI_WAIT: begin
                dma_dir      = 1'b0;
                dma_mode     = DMA_STORE_OI;
                perf_en_o_wr = 1'b1;
            end

            ST_NEXT_I: begin
                if (!i_last) en_next_i = 1'b1;
            end

            ST_DONE: begin
                accel_busy    = 1'b0;
                accel_done    = 1'b1;
                perf_en_total = 1'b0;
            end

            default: ;
        endcase
    end

endmodule
