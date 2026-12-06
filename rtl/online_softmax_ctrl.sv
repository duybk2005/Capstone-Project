// =============================================================================
// Module      : online_softmax_ctrl
// Description : Complete Four-Stage Multi-Tile Controller for 3-SRAM Core:
//                 - Stage 1: Q_i * K_j^T, Causal Mask (causal_en), Rowmax m_ij
//                 - Stage 2: Shared Exp LUT (Port A) P_ij Overwrite & Rowsum l_ij
//                 - Stage 3: Online Update m_i_new, e1/e2 (Port B LUT), alpha,
//                            l_i_new, and 8-Stage Pipelined Reciprocal R_i
//                 - Stage 4: Streaming O_i_new = diag(R_i) * (diag(alpha)*O_i +
//                            e2 * P_ij * V_j^T) Overwrite into SRAM_OML (00..7F)
// =============================================================================
`timescale 1ns / 1ps

module online_softmax_ctrl (
    input  logic        clk,
    input  logic        rst_n,

    // System Handshake & Multi-Tile Configuration
    input  logic        start,
    input  logic        tile_req,
    input  logic        decode_mode,
    input  logic        causal_en,
    input  logic [5:0]  q_len,
    input  logic [5:0]  kv_len,
    input  logic        vj_wren,
    input  logic [6:0]  vj_addr,
    input  logic        vj_rdy,
    input  logic        ri_vld,
    input  logic        ri_pipe_busy,

    output logic        s1_k_done,
    output logic        vld_out,
    output logic        m_en,
    output logic        s_wr_vld,
    output logic        m_wr_vld,
    output logic        p_vld_out,
    output logic        p_wr_vld,
    output logic        l_vld_out,
    output logic        l_wr_vld,
    output logic        m_new_vld,
    output logic        m_new_wr_vld,
    output logic        e2_wr_vld,
    output logic        l_new_vld,
    output logic        l_new_wr_vld,
    output logic        alpha_wr_vld,
    output logic        ri_wr_vld,
    output logic        o_vld_out,
    output logic        o_wr_vld,
    output logic        tile_last,
    output logic        all_done,

    // 1. SRAM_QK Dual-Port Interface (256w x 128-bit = 4.00 KB)
    output logic [7:0]  qk_addr_a,
    output logic        qk_rden_a,
    output logic [7:0]  qk_addr_b,
    output logic        qk_rden_b,
    output logic        qk_wren_b,

    // 2. SRAM_SPM Dual-Port Interface (80w x 128-bit = 1.28 KB)
    output logic [6:0]  spm_addr_a,
    output logic        spm_wren_a,
    output logic [6:0]  spm_addr_b,
    output logic        spm_rden_b,
    output logic        spm_wren_b,

    // 3. SRAM_OML Dual-Port Interface (160w x 128-bit = 2.50 KB)
    output logic [7:0]  oml_addr_a,
    output logic        oml_rden_a,
    output logic        oml_wren_a,
    output logic [7:0]  oml_addr_b,
    output logic        oml_rden_b,
    output logic        oml_wren_b,

    // Stage 1, 2 & 4 Shared Dot-Product / LUT Control Interface
    output logic        pv_sel,
    output logic        dot_mode,
    output logic        dot_en,
    output logic        dot_clr,
    output logic        mask_sel,
    output logic [3:0]  p_col_sel,
    output logic        exp_rden_a,
    output logic        l_clr,

    // Stage 3 Online Rescale Datapath Control Interface
    output logic [3:0]  m_sel,
    output logic        diff_we,
    output logic [3:0]  buf_wr_ptr,
    output logic [3:0]  lut_ptr,
    output logic        e_sel,
    output logic        exp_rden_b,
    output logic        e1_ovw_en,
    output logic        e2_ovw_en,
    output logic [2:0]  l_sel,

    // Stage 4 Streaming O_i_new Datapath Control Interface
    output logic        ld_alpha_ri,
    output logic        ld_e2,
    output logic [3:0]  s4_row_lsb,
    output logic        en_c,
    output logic        en_d,
    output logic        d_we,
    output logic        d_clr,
    output logic        en_b,
    output logic        en_ri,
    output logic        en_q,
    output logic [3:0]  o_out_sel,
    output logic        clr_all_out
);

    // =========================================================================
    // (1) INTERNAL WIRES (FSM <-> DATAPATH)
    // =========================================================================
    logic clr_all;
    logic en_calc;
    logic en_mask;
    logic s1_done_st;

    logic chunk_last;
    logic diag_hit;
    logic col_last;
    logic row_last;
    logic tile_done;
    logic pipe_empty;
    logic calc_step_ok;
    logic mask_step_ok;
    logic p_busy;
    logic l_wren_d1;

    logic s3_busy;
    logic s3_en_diff;
    logic s3_en_lut1;
    logic s3_en_lut2;
    logic s3_en_lnew;
    logic s3_diff_done;
    logic s3_lut1_done;
    logic s3_lut2_done;
    logic l_grp_rdy;
    logic s3_half_done;
    logic s3_last_half;
    logic s3_lnew_done;
    logic ri_busy;

    logic s4_start_cond;
    logic s4_busy;
    logic s4_en_load;
    logic s4_en_calc;
    logic s4_en_post;
    logic s4_en_drain;
    logic s4_ld_done;
    logic s4_mac_done;
    logic s4_post_done;
    logic s4_chunk_last;
    logic s4_row_last;
    logic s4_drain_done;
    logic s4_done_flag;

    logic [6:0] s_wr_addr,  s_wr_addr_w;
    logic [6:0] p_rw_addr,  p_rw_addr_w;
    logic [7:0] l_wr_addr,  l_wr_addr_w;
    logic [7:0] ri_wr_addr, ri_wr_addr_w;

    assign clr_all_out = clr_all;
    assign s1_k_done   = s1_done_st;

    // =========================================================================
    // (2) STAGE 1 CONTROL PATH (PURE 4-STATE 3-BLOCK FSM)
    // =========================================================================
    typedef enum {
        IDLE,
        CALC_DOT,
        GEN_MASK,
        DONE
    } state_t;

    state_t state, next_state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= IDLE;
        else        state <= next_state;
    end

    always_comb begin
        next_state = state;

        case (state)
            IDLE: begin
                if (start && tile_req)
                    next_state = CALC_DOT;
            end

            CALC_DOT: begin
                if (calc_step_ok && chunk_last) begin
                    if (row_last && col_last)                                    next_state = DONE;
                    else if (causal_en && !decode_mode && diag_hit && !col_last) next_state = GEN_MASK;
                end
            end

            GEN_MASK: begin
                if (mask_step_ok && col_last) begin
                    if (row_last) next_state = DONE;
                    else          next_state = CALC_DOT;
                end
            end

            DONE: begin
                if (!start)
                    next_state = IDLE;
            end

            default: next_state = IDLE;
        endcase
    end

    always_comb begin
        clr_all    = 1'b0;
        en_calc    = 1'b0;
        en_mask    = 1'b0;
        qk_rden_a  = 1'b0;
        s1_done_st = 1'b0;
        all_done   = 1'b0;

        case (state)
            IDLE: begin
                clr_all = 1'b1;
            end

            CALC_DOT: begin
                en_calc   = calc_step_ok;
                qk_rden_a = calc_step_ok;
            end

            GEN_MASK: begin
                en_mask = mask_step_ok;
            end

            DONE: begin
                s1_done_st = 1'b1;
                all_done   = s4_done_flag;
            end

            default: ;
        endcase
    end

    // =========================================================================
    // (3) STAGE 1 DATAPATH (COUNTERS & LATENCY ALIGNMENT PIPELINE)
    // =========================================================================
    logic [4:0] eff_col_max;
    logic [4:0] eff_row_max;
    logic [4:0] row_cnt,   row_cnt_w;
    logic [4:0] col_cnt,   col_cnt_w;
    logic [1:0] chunk_cnt, chunk_cnt_w;

    always_comb begin
        eff_row_max = decode_mode       ? 5'd0  :
                      (q_len == 6'd0)   ? 5'd0  :
                      (q_len >= 6'd32)  ? 5'd31 : 5'(q_len - 6'd1);

        eff_col_max = (kv_len == 6'd0)  ? 5'd0  :
                      (kv_len >= 6'd32) ? 5'd31 : 5'(kv_len - 6'd1);

        chunk_last  = (chunk_cnt == 2'd3);
        diag_hit    = (col_cnt   == row_cnt);
        col_last    = (col_cnt   == eff_col_max);
        row_last    = (row_cnt   == eff_row_max);
        tile_done   = row_last && col_last && chunk_last;

        chunk_cnt_w = chunk_cnt + 2'd1;
        col_cnt_w   = col_last ? 5'd0 : (col_cnt + 5'd1);
        row_cnt_w   = row_cnt + 5'd1;

        qk_addr_a   = {1'b0, row_cnt, chunk_cnt};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            row_cnt   <= 5'd0;
            col_cnt   <= 5'd0;
            chunk_cnt <= 2'd0;
        end else if (clr_all) begin
            row_cnt   <= 5'd0;
            col_cnt   <= 5'd0;
            chunk_cnt <= 2'd0;
        end else if (en_calc) begin
            chunk_cnt <= chunk_cnt_w;
            if (chunk_last) begin
                col_cnt <= col_cnt_w;
                if (col_last && !row_last) row_cnt <= row_cnt_w;
            end
        end else if (en_mask) begin
            col_cnt <= col_cnt_w;
            if (col_last && !row_last) row_cnt <= row_cnt_w;
        end
    end

    logic       vld_in, tlast_in, spkt_in, rend_in, mpkt_in;
    logic       dot_en_d1,  dot_en_d1_w;
    logic       dot_clr_d1, dot_clr_d1_w;
    logic [2:0] vld_pipe,   vld_pipe_w;
    logic [2:0] tlast_pipe, tlast_pipe_w;
    logic [2:0] mask_pipe,  mask_pipe_w;
    logic [2:0] spkt_pipe,  spkt_pipe_w;
    logic [2:0] rend_pipe,  rend_pipe_w;
    logic [2:0] mpkt_pipe,  mpkt_pipe_w;
    logic       s_wren_d4,  s_wren_d4_w;
    logic       m_wren_d4,  m_wren_d4_w;
    logic       m_en_d1,    m_en_d1_w;

    always_comb begin
        vld_in       = (en_calc && chunk_last) || en_mask;
        tlast_in     = vld_in && row_last && col_last;
        spkt_in      = vld_in && ((col_cnt == 5'd15) || col_last);
        rend_in      = vld_in && col_last;
        mpkt_in      = vld_in && col_last && ((row_cnt == 5'd15) || row_last);

        dot_en_d1_w  = en_calc;
        dot_clr_d1_w = en_calc && (chunk_cnt == 2'd0);

        vld_pipe_w   = {vld_pipe[1:0],   vld_in};
        tlast_pipe_w = {tlast_pipe[1:0], tlast_in};
        mask_pipe_w  = {mask_pipe[1:0],  en_mask};
        spkt_pipe_w  = {spkt_pipe[1:0],  spkt_in};
        rend_pipe_w  = {rend_pipe[1:0],  rend_in};
        mpkt_pipe_w  = {mpkt_pipe[1:0],  mpkt_in};

        s_wren_d4_w  = spkt_pipe[2];
        m_wren_d4_w  = mpkt_pipe[2];
        m_en_d1_w    = rend_pipe[2];

        pipe_empty   = (vld_pipe == 3'b000) && !dot_en_d1 && !s_wren_d4 && !m_wren_d4 && !m_en_d1;

        vld_out      = vld_pipe[2];
        tile_last    = tlast_pipe[2];
        mask_sel     = !vld_pipe[2] || mask_pipe[2];
        m_en         = rend_pipe[2];

        spm_wren_a   = s_wren_d4;
        s_wr_vld     = s_wren_d4;
        m_wr_vld     = m_wren_d4;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dot_en_d1  <= 1'b0;
            dot_clr_d1 <= 1'b0;
            vld_pipe   <= 3'b000;
            tlast_pipe <= 3'b000;
            mask_pipe  <= 3'b000;
            spkt_pipe  <= 3'b000;
            rend_pipe  <= 3'b000;
            mpkt_pipe  <= 3'b000;
            s_wren_d4  <= 1'b0;
            m_wren_d4  <= 1'b0;
            m_en_d1    <= 1'b0;
        end else if (clr_all) begin
            dot_en_d1  <= 1'b0;
            dot_clr_d1 <= 1'b0;
            vld_pipe   <= 3'b000;
            tlast_pipe <= 3'b000;
            mask_pipe  <= 3'b000;
            spkt_pipe  <= 3'b000;
            rend_pipe  <= 3'b000;
            mpkt_pipe  <= 3'b000;
            s_wren_d4  <= 1'b0;
            m_wren_d4  <= 1'b0;
            m_en_d1    <= 1'b0;
        end else begin
            dot_en_d1  <= dot_en_d1_w;
            dot_clr_d1 <= dot_clr_d1_w;
            vld_pipe   <= vld_pipe_w;
            tlast_pipe <= tlast_pipe_w;
            mask_pipe  <= mask_pipe_w;
            spkt_pipe  <= spkt_pipe_w;
            rend_pipe  <= rend_pipe_w;
            mpkt_pipe  <= mpkt_pipe_w;
            s_wren_d4  <= s_wren_d4_w;
            m_wren_d4  <= m_wren_d4_w;
            m_en_d1    <= m_en_d1_w;
        end
    end

    // =========================================================================
    // (4) STAGE 2 CONTROL & DATAPATH (19-CYCLE/PACK PORT-B READ, LUT P_ij, l_ij)
    // =========================================================================
    typedef enum {
        S2_IDLE,
        S2_RUN_PACK
    } state_s2_t;

    state_s2_t  state_s2, next_state_s2;
    logic [4:0] p_step,     p_step_w;
    logic       p_pack_idx, p_pack_idx_w;
    logic [4:0] p_row_cnt,  p_row_cnt_w;
    logic       p_last_pack;
    logic       p_step_end;
    logic       l_pkt_in;
    logic       s2_rdy_calc, s2_rdy_mask, s3_grp_rdy, row_end_rdy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       state_s2 <= S2_IDLE;
        else if (clr_all) state_s2 <= S2_IDLE;
        else              state_s2 <= next_state_s2;
    end

    always_comb begin
        next_state_s2 = state_s2;

        case (state_s2)
            S2_IDLE: begin
                if (m_en_d1)
                    next_state_s2 = S2_RUN_PACK;
            end

            S2_RUN_PACK: begin
                if (p_step_end && p_last_pack && !m_en_d1)
                    next_state_s2 = S2_IDLE;
            end

            default: next_state_s2 = S2_IDLE;
        endcase
    end

    always_comb begin
        p_busy = 1'b0;
        case (state_s2)
            S2_RUN_PACK: p_busy = 1'b1;
            default:     p_busy = 1'b0;
        endcase
    end

    always_comb begin
        p_last_pack  = (p_pack_idx == (eff_col_max >= 5'd16));
        p_step_end   = (p_step == 5'd18);

        s2_rdy_calc  = (rend_pipe == 3'b000) && !m_en_d1 &&
                       (!p_busy || (p_last_pack && (p_step >= 5'd11)));
        s2_rdy_mask  = (rend_pipe == 3'b000) && !m_en_d1 &&
                       (!p_busy || (p_last_pack && (p_step >= 5'd14)));
        s3_grp_rdy   = (mpkt_pipe == 3'b000) && !m_wren_d4 && !s3_busy && !ri_busy;
        row_end_rdy  = (((row_cnt != 5'd15) && !row_last) || s3_grp_rdy);

        calc_step_ok = tile_req && (!(col_last && (chunk_cnt == 2'd0)) || (s2_rdy_calc && row_end_rdy));
        mask_step_ok = tile_req && (!col_last || (s2_rdy_mask && row_end_rdy));

        p_step_w     = p_step_end ? 5'd0 : (p_step + 5'd1);
        p_pack_idx_w = (p_step_end && !p_last_pack) ? 1'b1 :
                       (p_step_end &&  p_last_pack) ? 1'b0 : p_pack_idx;
        p_row_cnt_w  = p_row_cnt + 5'd1;

        p_col_sel    = (p_step >= 5'd1 && p_step <= 5'd16) ? 4'(p_step - 5'd1) : 4'd0;
        exp_rden_a   = p_busy && (p_step >= 5'd1 && p_step <= 5'd16);
        p_vld_out    = p_busy && (p_step >= 5'd2 && p_step <= 5'd17);
        p_wr_vld     = p_busy && p_step_end;
        l_vld_out    = p_busy && p_step_end && p_last_pack;
        l_clr        = clr_all || (p_busy && (p_step == 5'd0) && (p_pack_idx == 1'b0));

        l_pkt_in     = l_vld_out && ((p_row_cnt[2:0] == 3'd7) || (p_row_cnt == eff_row_max));
        l_wr_vld     = l_wren_d1;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p_step     <= 5'd0;
            p_pack_idx <= 1'b0;
            p_row_cnt  <= 5'd0;
            l_wren_d1  <= 1'b0;
        end else if (clr_all) begin
            p_step     <= 5'd0;
            p_pack_idx <= 1'b0;
            p_row_cnt  <= 5'd0;
            l_wren_d1  <= 1'b0;
        end else begin
            l_wren_d1  <= l_pkt_in;
            if (!p_busy) begin
                p_step     <= 5'd0;
                p_pack_idx <= 1'b0;
            end else begin
                p_step     <= p_step_w;
                p_pack_idx <= p_pack_idx_w;
                if (l_vld_out) p_row_cnt <= p_row_cnt_w;
            end
        end
    end

    // =========================================================================
    // (5) STAGE 3 CONTROL PATH (PURE 6-STATE 3-BLOCK FSM)
    // =========================================================================
    typedef enum {
        S3_IDLE,
        S3_CALC_DIFF,
        S3_LUT_E1,
        S3_LUT_E2,
        S3_WAIT_L,
        S3_RESCALE_L
    } state_s3_t;

    state_s3_t state_s3, next_state_s3;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       state_s3 <= S3_IDLE;
        else if (clr_all) state_s3 <= S3_IDLE;
        else              state_s3 <= next_state_s3;
    end

    always_comb begin
        next_state_s3 = state_s3;

        case (state_s3)
            S3_IDLE: begin
                if (m_wren_d4)
                    next_state_s3 = S3_CALC_DIFF;
            end

            S3_CALC_DIFF: begin
                if (s3_diff_done)
                    next_state_s3 = S3_LUT_E1;
            end

            S3_LUT_E1: begin
                if (s3_lut1_done)
                    next_state_s3 = S3_LUT_E2;
            end

            S3_LUT_E2: begin
                if (s3_lut2_done)
                    next_state_s3 = S3_WAIT_L;
            end

            S3_WAIT_L: begin
                if (l_grp_rdy)
                    next_state_s3 = S3_RESCALE_L;
            end

            S3_RESCALE_L: begin
                if (s3_lnew_done)
                    next_state_s3 = S3_IDLE;
            end

            default: next_state_s3 = S3_IDLE;
        endcase
    end

    always_comb begin
        s3_busy    = 1'b0;
        s3_en_diff = 1'b0;
        s3_en_lut1 = 1'b0;
        s3_en_lut2 = 1'b0;
        s3_en_lnew = 1'b0;
        e_sel      = 1'b0;

        case (state_s3)
            S3_CALC_DIFF: begin
                s3_busy    = 1'b1;
                s3_en_diff = 1'b1;
            end

            S3_LUT_E1: begin
                s3_busy    = 1'b1;
                s3_en_lut1 = 1'b1;
            end

            S3_LUT_E2: begin
                s3_busy    = 1'b1;
                s3_en_lut2 = 1'b1;
                e_sel      = 1'b1;
            end

            S3_WAIT_L: begin
                s3_busy    = 1'b1;
            end

            S3_RESCALE_L: begin
                s3_busy    = 1'b1;
                s3_en_lnew = 1'b1;
            end

            default: ;
        endcase
    end

    // =========================================================================
    // (6) STAGE 3 & RECIPROCAL R_i DATAPATH COUNTERS
    // =========================================================================
    logic [4:0] s3_cnt,      s3_cnt_w;
    logic       s3_grp_idx,  s3_grp_idx_w;
    logic       s3_half,     s3_half_w;
    logic       s3_cnt_en;
    logic       s3_step_end;
    logic [7:0] target_l_addr;

    logic [2:0] ri_elem_cnt, ri_elem_cnt_w;
    logic       ri_pkt_in;
    logic       ri_pkt_d1;
    logic       ri_wren_q;

    always_comb begin
        s3_diff_done  = decode_mode ? (s3_cnt == 5'd2) : (s3_cnt == 5'd17);
        s3_lut1_done  = decode_mode ? (s3_cnt == 5'd1) : (s3_cnt == 5'd16);
        s3_lut2_done  = decode_mode ? (s3_cnt == 5'd2) : (s3_cnt == 5'd17);
        s3_half_done  = decode_mode ? (s3_cnt == 5'd2) : (s3_cnt == 5'd9);
        s3_last_half  = (s3_half == 1'b1) ||
                        (!s3_grp_idx && (eff_row_max < 5'd8)) ||
                        ( s3_grp_idx && (eff_row_max < 5'd24));
        s3_lnew_done  = s3_half_done && s3_last_half;

        target_l_addr = (!s3_grp_idx) ? ((eff_row_max < 5'd8)  ? 8'h81 : 8'h82) :
                                        ((eff_row_max < 5'd24) ? 8'h83 : 8'h84);
        l_grp_rdy     = (l_wr_addr >= target_l_addr) && !l_wren_d1;

        s3_cnt_en     = s3_en_diff || s3_en_lut1 || s3_en_lut2 || s3_en_lnew;
        s3_step_end   = (s3_en_diff && s3_diff_done) ||
                        (s3_en_lut1 && s3_lut1_done) ||
                        (s3_en_lut2 && s3_lut2_done) ||
                        (s3_en_lnew && s3_half_done);
        s3_cnt_w      = s3_step_end ? 5'd0 : (s3_cnt + 5'd1);
        s3_half_w     = s3_last_half ? 1'b0 : 1'b1;
        s3_grp_idx_w  = ~s3_grp_idx;

        m_sel         = (s3_cnt >= 5'd1 && s3_cnt <= 5'd16) ? 4'(s3_cnt - 5'd1) : 4'd0;
        l_sel         = (s3_cnt >= 5'd1 && s3_cnt <= 5'd8)  ? 3'(s3_cnt - 5'd1) : 3'd0;

        diff_we       = s3_en_diff && (decode_mode ? (s3_cnt == 5'd1) : (s3_cnt >= 5'd1 && s3_cnt <= 5'd16));
        m_new_vld     = diff_we;
        m_new_wr_vld  = s3_en_diff && s3_diff_done;

        buf_wr_ptr    = 4'(s3_cnt - 5'd1);
        lut_ptr       = s3_en_lnew ? {s3_half, l_sel} : s3_cnt[3:0];
        exp_rden_b    = (s3_en_lut1 || s3_en_lut2) && (decode_mode ? (s3_cnt == 5'd0) : (s3_cnt <= 5'd15));
        e1_ovw_en     = s3_en_lut1 && (decode_mode ? (s3_cnt == 5'd1) : (s3_cnt >= 5'd1));
        e2_ovw_en     = s3_en_lut2 && (decode_mode ? (s3_cnt == 5'd1) : (s3_cnt >= 5'd1 && s3_cnt <= 5'd16));
        e2_wr_vld     = s3_en_lut2 && s3_lut2_done;

        l_new_vld     = s3_en_lnew && (decode_mode ? (s3_cnt == 5'd1) : (s3_cnt >= 5'd1 && s3_cnt <= 5'd8));
        l_new_wr_vld  = s3_en_lnew && s3_half_done;
        alpha_wr_vld  = l_new_wr_vld;

        ri_elem_cnt_w = decode_mode ? 3'd0 : (ri_elem_cnt + 3'd1);
        ri_pkt_in     = ri_vld && (decode_mode ? (ri_elem_cnt == 3'd0) : (ri_elem_cnt == 3'd7));
        ri_wr_vld     = ri_wren_q;
        ri_busy       = ri_pipe_busy || ri_pkt_d1 || ri_wren_q;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_cnt      <= 5'd0;
            s3_grp_idx  <= 1'b0;
            s3_half     <= 1'b0;
            ri_elem_cnt <= 3'd0;
            ri_pkt_d1   <= 1'b0;
            ri_wren_q   <= 1'b0;
        end else if (clr_all) begin
            s3_cnt      <= 5'd0;
            s3_grp_idx  <= 1'b0;
            s3_half     <= 1'b0;
            ri_elem_cnt <= 3'd0;
            ri_pkt_d1   <= 1'b0;
            ri_wren_q   <= 1'b0;
        end else begin
            if (!s3_cnt_en) s3_cnt <= 5'd0;
            else            s3_cnt <= s3_cnt_w;

            if (!s3_busy) begin
                s3_half <= 1'b0;
            end else if (s3_en_lnew && s3_half_done) begin
                s3_half <= s3_half_w;
                if (s3_last_half) s3_grp_idx <= s3_grp_idx_w;
            end

            if (ri_vld) ri_elem_cnt <= ri_elem_cnt_w;
            ri_pkt_d1 <= ri_pkt_in;
            ri_wren_q <= ri_pkt_d1;
        end
    end

    // =========================================================================
    // (7) STAGE 4 CONTROL PATH (PURE 5-STATE 3-BLOCK FSM FOR O_i_new)
    // =========================================================================
    typedef enum {
        S4_IDLE,
        S4_LOAD_ROW,
        S4_CALC_CHUNK,
        S4_POST_CHUNK,
        S4_DRAIN
    } state_s4_t;

    state_s4_t state_s4, next_state_s4;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       state_s4 <= S4_IDLE;
        else if (clr_all) state_s4 <= S4_IDLE;
        else              state_s4 <= next_state_s4;
    end

    always_comb begin
        next_state_s4 = state_s4;

        case (state_s4)
            S4_IDLE: begin
                if (s4_start_cond)
                    next_state_s4 = S4_LOAD_ROW;
            end

            S4_LOAD_ROW: begin
                if (s4_ld_done)
                    next_state_s4 = S4_CALC_CHUNK;
            end

            S4_CALC_CHUNK: begin
                if (s4_mac_done)
                    next_state_s4 = S4_POST_CHUNK;
            end

            S4_POST_CHUNK: begin
                if (s4_post_done) begin
                    if (!s4_chunk_last)    next_state_s4 = S4_CALC_CHUNK;
                    else if (!s4_row_last) next_state_s4 = S4_LOAD_ROW;
                    else                   next_state_s4 = S4_DRAIN;
                end
            end

            S4_DRAIN: begin
                if (s4_drain_done)
                    next_state_s4 = S4_IDLE;
            end

            default: next_state_s4 = S4_IDLE;
        endcase
    end

    always_comb begin
        s4_busy     = 1'b0;
        s4_en_load  = 1'b0;
        s4_en_calc  = 1'b0;
        s4_en_post  = 1'b0;
        s4_en_drain = 1'b0;

        case (state_s4)
            S4_LOAD_ROW: begin
                s4_busy    = 1'b1;
                s4_en_load = 1'b1;
            end

            S4_CALC_CHUNK: begin
                s4_busy    = 1'b1;
                s4_en_calc = 1'b1;
            end

            S4_POST_CHUNK: begin
                s4_busy    = 1'b1;
                s4_en_post = 1'b1;
            end

            S4_DRAIN: begin
                s4_busy     = 1'b1;
                s4_en_drain = 1'b1;
            end

            default: ;
        endcase
    end

    // =========================================================================
    // (8) STAGE 4 DATAPATH & SHARED SRAM_QK / SRAM_SPM / SRAM_OML ARBITRATION
    // =========================================================================
    logic [5:0] s4_cnt,       s4_cnt_w;
    logic [4:0] o_row,        o_row_w;
    logic [1:0] d_chunk,      d_chunk_w;
    logic       s4_has_2packs;
    logic       s4_step_end;
    logic       s4_issue_vld;
    logic [3:0] s4_lane;
    logic       s4_k_pack;
    logic       s4_dot_en_d1,  s4_dot_en_d1_w;
    logic       s4_dot_clr_d1, s4_dot_clr_d1_w;
    logic       s4_uvld_in;
    logic [2:0] s4_uvld_pipe,  s4_uvld_pipe_w;
    logic       d_we_q;
    logic       o_stream_pend;

    logic [6:0] s4_spm_addr_b;
    logic [7:0] s4_qk_addr_b;
    logic [7:0] s3_oml_addr_a;
    logic       s3_oml_rden_a;

    always_comb begin
        s4_start_cond   = s1_done_st && pipe_empty && !p_busy && !l_wren_d1 &&
                          !s3_busy && !ri_busy && vj_rdy && !s4_done_flag;

        s4_has_2packs   = (eff_col_max >= 5'd16);
        s4_ld_done      = (s4_cnt == 6'd2);
        s4_mac_done     = s4_has_2packs ? (s4_cnt == 6'd35) : (s4_cnt == 6'd19);
        s4_post_done    = (s4_cnt == 6'd3);
        s4_drain_done   = (s4_cnt == 6'd15);
        s4_chunk_last   = (d_chunk == 2'd3);
        s4_row_last     = (o_row == eff_row_max);

        s4_step_end     = (s4_en_load  && s4_ld_done)  ||
                          (s4_en_calc  && s4_mac_done) ||
                          (s4_en_post  && s4_post_done)||
                          (s4_en_drain && s4_drain_done);
        s4_cnt_w        = s4_step_end ? 6'd0 : (s4_cnt + 6'd1);
        d_chunk_w       = s4_chunk_last ? 2'd0 : (d_chunk + 2'd1);
        o_row_w         = o_row + 5'd1;

        s4_issue_vld    = s4_en_calc && (s4_has_2packs ? (s4_cnt <= 6'd31) : (s4_cnt <= 6'd15));
        s4_lane         = s4_has_2packs ? s4_cnt[4:1] : s4_cnt[3:0];
        s4_k_pack       = s4_has_2packs ? s4_cnt[0]   : 1'b0;

        s4_spm_addr_b   = s4_has_2packs ? {1'b0, o_row, s4_k_pack} : {2'b00, o_row};
        s4_qk_addr_b    = {1'b1, d_chunk, s4_lane, s4_k_pack};

        s4_dot_en_d1_w  = s4_issue_vld;
        s4_dot_clr_d1_w = s4_issue_vld && (s4_k_pack == 1'b0);
        s4_uvld_in      = s4_issue_vld && (s4_k_pack == s4_has_2packs);
        s4_uvld_pipe_w  = {s4_uvld_pipe[1:0], s4_uvld_in};

        ld_alpha_ri     = s4_en_load && (s4_cnt == 6'd1);
        ld_e2           = s4_en_load && (s4_cnt == 6'd2);
        s4_row_lsb      = o_row[3:0];

        en_c            = s4_en_calc && (s4_cnt == 6'd1);
        en_d            = s4_uvld_pipe[2];
        d_we            = d_we_q;
        en_b            = s4_en_post && (s4_cnt == 6'd0);
        en_ri           = s4_en_post && (s4_cnt == 6'd1);
        en_q            = s4_en_post && (s4_cnt == 6'd2);
        o_wr_vld        = s4_en_post && (s4_cnt == 6'd3);
        d_clr           = clr_all || en_b;

        o_vld_out       = (s4_en_drain && (s4_cnt <= 6'd15)) ||
                          (s4_en_calc  && o_stream_pend && (s4_cnt <= 6'd15));
        o_out_sel       = s4_cnt[3:0];

        // Shared Dot-Product Control (Stage 1 vs Stage 4)
        pv_sel          = s4_busy;
        dot_mode        = s4_busy;
        dot_en          = s4_busy ? s4_dot_en_d1  : dot_en_d1;
        dot_clr         = s4_busy ? s4_dot_clr_d1 : dot_clr_d1;

        // 1. Shared SRAM_QK Port B
        qk_wren_b       = vj_wren && !en_calc && !s4_busy;
        qk_rden_b       = s4_busy ? s4_issue_vld : en_calc;
        qk_addr_b       = qk_wren_b ? {1'b1, vj_addr} :
                          s4_busy   ? s4_qk_addr_b    : {1'b1, col_cnt, chunk_cnt};

        // 2. Shared SRAM_SPM Port A & Port B
        s_wr_addr_w     = s_wr_addr + 7'd1;
        p_rw_addr_w     = p_rw_addr + 7'd1;
        l_wr_addr_w     = l_wr_addr + 8'd1;
        ri_wr_addr_w    = ri_wr_addr + 8'd1;

        spm_addr_a      = s_wr_addr;
        spm_addr_b      = s4_busy ? s4_spm_addr_b : p_rw_addr;
        spm_rden_b      = s4_busy ? s4_issue_vld : (p_busy && (p_step <= 5'd16));
        spm_wren_b      = !s4_busy && p_wr_vld;

        // 3. Shared Dual-Port SRAM_OML
        s3_oml_addr_a   = 8'h80 + {6'd0, s3_grp_idx, s3_half};
        s3_oml_rden_a   = s3_en_lnew && (decode_mode ? (s3_cnt == 5'd0) : (s3_cnt <= 5'd7));

        if (s4_busy) begin
            oml_addr_a  = o_wr_vld ? {1'b0, o_row, d_chunk} :
                          (s4_cnt == 6'd0) ? (8'h8A + {6'd0, o_row[4:3]}) :
                                             (8'h8E + {7'd0, o_row[4]});
            oml_rden_a  = s4_en_load && (s4_cnt <= 6'd1);
            oml_wren_a  = o_wr_vld;

            oml_addr_b  = s4_en_load ? (8'h90 + {6'd0, o_row[4:3]}) :
                                       {1'b0, o_row, d_chunk};
            oml_rden_b  = (s4_en_load && (s4_cnt == 6'd0)) ||
                          (s4_en_calc && (s4_cnt == 6'd0));
            oml_wren_b  = 1'b0;
        end else begin
            oml_addr_a  = l_wren_d1    ? l_wr_addr  :
                          ri_wren_q    ? ri_wr_addr :
                          alpha_wr_vld ? (8'h8A + {6'd0, s3_grp_idx, s3_half}) :
                                         s3_oml_addr_a;
            oml_rden_a  = s3_oml_rden_a && !l_wren_d1 && !ri_wren_q && !alpha_wr_vld;
            oml_wren_a  = l_wren_d1 || ri_wren_q || alpha_wr_vld;

            oml_addr_b  = s3_en_diff ? (8'h84 + {7'd0, s3_grp_idx}) :
                          s3_en_lut2 ? (8'h8E + {7'd0, s3_grp_idx}) :
                                       (8'h86 + {6'd0, s3_grp_idx, s3_half});
            oml_rden_b  = (s3_en_diff && (decode_mode ? (s3_cnt == 5'd0) : (s3_cnt <= 5'd15))) ||
                          (s3_en_lnew && (decode_mode ? (s3_cnt == 5'd0) : (s3_cnt <= 5'd7)));
            oml_wren_b  = m_new_wr_vld || e2_wr_vld || l_new_wr_vld;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s4_cnt        <= 6'd0;
            o_row         <= 5'd0;
            d_chunk       <= 2'd0;
            s4_dot_en_d1  <= 1'b0;
            s4_dot_clr_d1 <= 1'b0;
            s4_uvld_pipe  <= 3'b000;
            d_we_q        <= 1'b0;
            o_stream_pend <= 1'b0;
            s4_done_flag  <= 1'b0;
            s_wr_addr     <= 7'h00;
            p_rw_addr     <= 7'h00;
            l_wr_addr     <= 8'h80;
            ri_wr_addr    <= 8'h90;
        end else if (clr_all) begin
            s4_cnt        <= 6'd0;
            o_row         <= 5'd0;
            d_chunk       <= 2'd0;
            s4_dot_en_d1  <= 1'b0;
            s4_dot_clr_d1 <= 1'b0;
            s4_uvld_pipe  <= 3'b000;
            d_we_q        <= 1'b0;
            o_stream_pend <= 1'b0;
            s4_done_flag  <= 1'b0;
            s_wr_addr     <= 7'h00;
            p_rw_addr     <= 7'h00;
            l_wr_addr     <= 8'h80;
            ri_wr_addr    <= 8'h90;
        end else begin
            s4_dot_en_d1  <= s4_dot_en_d1_w;
            s4_dot_clr_d1 <= s4_dot_clr_d1_w;
            s4_uvld_pipe  <= s4_uvld_pipe_w;
            d_we_q        <= en_d;

            if (!s4_busy) begin
                s4_cnt  <= 6'd0;
                o_row   <= 5'd0;
                d_chunk <= 2'd0;
            end else begin
                s4_cnt <= s4_cnt_w;
                if (s4_en_post && s4_post_done) begin
                    if (!s4_chunk_last) begin
                        d_chunk <= d_chunk_w;
                    end else if (!s4_row_last) begin
                        d_chunk <= 2'd0;
                        o_row   <= o_row_w;
                    end
                end
                if (s4_en_drain && s4_drain_done)
                    s4_done_flag <= 1'b1;
            end

            if (o_wr_vld)
                o_stream_pend <= 1'b1;
            else if ((s4_en_calc || s4_en_drain) && (s4_cnt == 6'd15))
                o_stream_pend <= 1'b0;

            if (s_wren_d4) s_wr_addr  <= s_wr_addr_w;
            if (p_wr_vld)  p_rw_addr  <= p_rw_addr_w;
            if (l_wren_d1) l_wr_addr  <= l_wr_addr_w;
            if (ri_wren_q) ri_wr_addr <= ri_wr_addr_w;
        end
    end

endmodule
