// =============================================================================
// Module      : core_online_softmax
// Description : Multi-Tile Ready 4-Stage Tiled FlashAttention Core (<= 8 KB M10K)
//               Built directly on proven core_online_softmax_decode with:
//                 1. Dynamic Qi Port A write & O_i Port B readout
//                 2. Zero-cycle first_tile state initialization (m_i, l_i, O_i)
//                 3. causal_en, scale_en (/8 vs /1), and arbitrary (q_len, kv_len)
// =============================================================================
`timescale 1ns / 1ps

module core_online_softmax (
    input  logic               clk,
    input  logic               rst_n,

    // System & Multi-Tile Configuration
    input  logic               start,
    input  logic               tile_req,
    input  logic               decode_mode,
    input  logic               scale_en,
    input  logic               causal_en,
    input  logic               first_tile,
    input  logic [5:0]         q_len,
    input  logic [5:0]         kv_len,

    // External Qi Write Port (SRAM_QK Port A: 0x00..0x7F when idle)
    input  logic               qi_wren,
    input  logic [6:0]         qi_addr,
    input  logic [127:0]       qi_wdata,

    // External Kj / Vj^T Write Port (SRAM_QK Port B: 0x80..0xFF)
    input  logic               vj_wren,
    input  logic [6:0]         vj_addr,
    input  logic [127:0]       vj_wdata,
    input  logic               vj_rdy,

    // External O_i Readout Port (SRAM_OML Port B: 0x00..0x7F, #1 cycle latency)
    input  logic               oi_rden,
    input  logic [6:0]         oi_addr,
    output logic [127:0]       oi_rdata,

    // Status & Streaming Outputs
    output logic               s1_k_done,
    output logic               all_done,
    output logic               s_vld_out,
    output logic               m_vld_out,
    output logic               p_vld_out,
    output logic               l_vld_out,
    output logic               s3_m_vld_out,
    output logic               s3_l_vld_out,
    output logic               ri_vld_out,
    output logic               o_vld_out,

    output logic signed [7:0]  s_ij_mask,
    output logic signed [7:0]  m_ij,
    output logic [7:0]         p_ij,
    output logic [12:0]        l_ij,
    output logic signed [7:0]  m_i_new,
    output logic [15:0]        l_i_new,
    output logic [7:0]         e1,
    output logic [7:0]         e2,
    output logic [15:0]        R_i,
    output logic signed [7:0]  o_i_new
);

    // =========================================================================
    // INTERNAL INTERCONNECT WIRES
    // =========================================================================
    logic [7:0]         qk_addr_a, qk_mux_addr_a;
    logic               qk_rden_a, qk_mux_wren_a;
    logic [7:0]         qk_addr_b;
    logic               qk_rden_b;
    logic               qk_wren_b;

    logic [6:0]         spm_addr_a;
    logic               spm_wren_a;
    logic [6:0]         spm_addr_b;
    logic               spm_rden_b;
    logic               spm_wren_b;

    logic [7:0]         oml_addr_a;
    logic               oml_rden_a;
    logic               oml_wren_a;
    logic [7:0]         oml_addr_b, oml_mux_addr_b;
    logic               oml_rden_b, oml_mux_rden_b;
    logic               oml_wren_b;

    logic [127:0]       q_vec;
    logic [127:0]       kv_vec;
    logic [127:0]       dot_a_vec;
    logic [127:0]       s_pack_out;
    logic [127:0]       m_pack_out;
    logic [127:0]       p_pack_out;
    logic [127:0]       l_pack_out;
    logic [127:0]       spm_wdata_b;
    logic [127:0]       s_rd_vec;
    logic [127:0]       spm_qa_unused;
    logic [127:0]       oml_q_a;
    logic [127:0]       oml_q_b;
    logic [127:0]       oml_wdata_a;
    logic [127:0]       oml_wdata_b;
    logic [127:0]       m_ij_s3_vec;
    logic [127:0]       m_new_pack;
    logic [127:0]       l_new_pack;
    logic [127:0]       alpha_pack;
    logic [127:0]       ri_pack;
    logic [127:0]       e1_vec;
    logic [127:0]       e2_vec;
    logic [127:0]       o_new_pack, o_new_pack_w;
    logic [127:0]       o_new_stream_reg;

    logic               vld_out, s_wr_vld, m_wr_vld, p_wr_vld, l_wr_vld;
    logic               m_new_vld, m_new_wr_vld, l_new_vld, l_new_wr_vld;
    logic               ri_wr_vld, o_wr_vld, tile_last;

    logic               pv_sel, dot_mode, dot_en, dot_clr, mask_sel, clr_all;
    logic signed [7:0]  s_ij;
    logic signed [20:0] u_raw_out;
    logic               m_en;
    logic signed [7:0]  m_old;
    logic               max_sel;
    logic               s_pack_clr, m_pack_clr;

    logic [3:0]         p_col_sel;
    logic               exp_rden_a, l_clr;
    logic signed [7:0]  s_rd_elem, m_row;
    logic [7:0]         diff, p_ij_raw;
    logic               p_pack_clr, l_pack_clr;
    logic [15:0]        l_old, l_ij_w;

    logic [3:0]         m_sel, buf_wr_ptr, lut_ptr;
    logic               diff_we, e_sel, exp_rden_b, e1_ovw_en, e2_ovw_en, e2_wr_vld;
    logic [2:0]         l_sel;
    logic               alpha_wr_vld;

    logic signed [7:0]  m_i_elem, m_ij_elem, m_new_elem;
    logic [7:0]         diff1, diff2;
    logic               m_new_clr;
    logic [7:0]         e1_byte, e2_byte, exp_addr_b, exp_q_b;
    logic [15:0]        l_i_elem, l_ij_elem;
    logic [23:0]        alpha_full, term2_full;
    logic [15:0]        alpha, term2_u16;
    logic [16:0]        l_sum_u17;
    logic [15:0]        l_new_elem;
    logic               l_new_clr, ri_pipe_busy, ri_pack_clr;

    logic               ld_alpha_ri, ld_e2;
    logic [3:0]         s4_row_lsb;
    logic               en_c, en_d, d_we, d_clr, en_b, en_ri, en_q;
    logic [3:0]         o_out_sel;

    logic [15:0]        alpha_row, ri_row;
    logic [7:0]         e2_row;
    logic signed [16:0] alpha_s17, ri_s17;
    logic signed [8:0]  e2_s9;
    logic signed [7:0]  o_i_lane_c  [0:15];
    logic signed [24:0] prod_coi_c  [0:15];
    logic signed [15:0][23:0] c_vec, c_reg_w;

    logic signed [29:0] prod_eu_c, sh_eu_c;
    logic signed [23:0] d_ij, d_ij_w;
    logic [383:0]       d_vec_384;

    logic signed [23:0] d_lane_c    [0:15];
    logic signed [24:0] sum_cd_c    [0:15];
    logic signed [15:0][23:0] B, b_reg_w;
    logic signed [15:0][40:0] prod_rb_reg, prod_rb_w;
    logic signed [40:0] sh_rb_c     [0:15];

    always_comb begin
        qk_mux_addr_a  = qi_wren ? {1'b0, qi_addr} : qk_addr_a;
        qk_mux_wren_a  = qi_wren && !qk_rden_a;

        oml_mux_addr_b = oi_rden ? {1'b0, oi_addr} : oml_addr_b;
        oml_mux_rden_b = oi_rden || oml_rden_b;
        oi_rdata       = oml_q_b;

        s_vld_out      = vld_out;
        m_vld_out      = m_en;
        s3_m_vld_out   = m_new_vld;
        s3_l_vld_out   = l_new_vld;
    end

    // =========================================================================
    // SUBMODULE 1: SRAM_QK (256 x 128-bit = 4.00 KB)
    // =========================================================================
    SRAM_QK u_sram_qk (
        .clock     (clk),
        .address_a (qk_mux_addr_a),
        .data_a    (qi_wdata),
        .rden_a    (qk_rden_a),
        .wren_a    (qk_mux_wren_a),
        .q_a       (q_vec),
        .address_b (qk_addr_b),
        .data_b    (vj_wdata),
        .rden_b    (qk_rden_b),
        .wren_b    (qk_wren_b),
        .q_b       (kv_vec)
    );

    // =========================================================================
    // SUBMODULE 2: MUX 2:1 & DUAL-MODE 16x16 DOT-PRODUCT CORE
    // =========================================================================
    always_comb begin
        dot_a_vec = pv_sel ? s_rd_vec : q_vec;
    end

    dot_16x16 u_dot_16x16 (
        .clk      (clk),
        .rst_n    (rst_n),
        .en       (dot_en),
        .clr      (dot_clr),
        .dot_mode (dot_mode),
        .scale_en (scale_en),
        .a_in     (dot_a_vec),
        .b_in     (kv_vec),
        .acc_out  (s_ij),
        .raw_out  (u_raw_out)
    );

    // =========================================================================
    // BLOCK 1: STAGE 1 CAUSAL MASK & ROW-MAX DATAPATH
    // =========================================================================
    always_comb begin
        s_ij_mask  = mask_sel ? -8'sd128 : s_ij;
        s_pack_clr = clr_all || spm_wren_a;

        max_sel    = (s_ij_mask > m_old);
        m_ij       = max_sel ? s_ij_mask : m_old;
        m_pack_clr = clr_all || m_wr_vld;
    end

    pack_reg_16x8b u_s_pack_reg (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (s_pack_clr),
        .we        (vld_out),
        .step      (vld_out),
        .init_byte (8'h80),
        .din       (8'(s_ij_mask)),
        .m_old     (),
        .dout      (s_pack_out)
    );

    pack_reg_16x8b u_m_pack_reg (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (m_pack_clr),
        .we        (vld_out),
        .step      (m_en),
        .init_byte (8'h80),
        .din       (8'(m_ij)),
        .m_old     (m_old),
        .dout      (m_pack_out)
    );

    always_ff @(posedge clk) begin
        if (clr_all)       m_ij_s3_vec <= {16{8'h80}};
        else if (m_wr_vld) m_ij_s3_vec <= m_pack_out;
    end

    // =========================================================================
    // SUBMODULE 3: SRAM_SPM (80 x 128-bit = 1.28 KB)
    // =========================================================================
    always_comb begin
        spm_wdata_b = p_pack_out;
    end

    SRAM_SPM u_sram_spm (
        .clock     (clk),
        .address_a (spm_addr_a),
        .data_a    (s_pack_out),
        .rden_a    (1'b0),
        .wren_a    (spm_wren_a),
        .q_a       (spm_qa_unused),
        .address_b (spm_addr_b),
        .data_b    (spm_wdata_b),
        .rden_b    (spm_rden_b),
        .wren_b    (spm_wren_b),
        .q_b       (s_rd_vec)
    );

    // =========================================================================
    // BLOCK 2: STAGE 2 UNPACK 16:1, m_row REG, SUBTRACTOR & ROW-SUM ACCUMULATOR
    // =========================================================================
    always_comb begin
        s_rd_elem  = signed'(s_rd_vec[p_col_sel*8 +: 8]);
        diff       = (s_rd_elem == -8'sd128) ? 8'hFF : 8'(m_row - s_rd_elem);
        p_ij       = p_vld_out ? p_ij_raw : 8'd0;
        p_pack_clr = clr_all || p_wr_vld;

        l_ij_w     = l_old + {8'd0, p_ij};
        l_ij       = l_old[12:0];
        l_pack_clr = clr_all || l_wr_vld;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)       m_row <= -8'sd128;
        else if (clr_all) m_row <= -8'sd128;
        else if (m_en)    m_row <= m_ij;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)         l_old <= 16'd0;
        else if (l_clr)     l_old <= 16'd0;
        else if (p_vld_out) l_old <= l_ij_w;
    end

    SRAM_EXP u_sram_exp (
        .clock     (clk),
        .address_a (diff),
        .rden_a    (exp_rden_a),
        .q_a       (p_ij_raw),
        .address_b (exp_addr_b),
        .rden_b    (exp_rden_b),
        .q_b       (exp_q_b)
    );

    pack_reg_16x8b u_p_pack_reg (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (p_pack_clr),
        .we        (p_vld_out),
        .step      (p_vld_out),
        .init_byte (8'h00),
        .din       (p_ij),
        .m_old     (),
        .dout      (p_pack_out)
    );

    pack_reg_8x16b u_l_pack_reg (
        .clk   (clk),
        .rst_n (rst_n),
        .clr   (l_pack_clr),
        .we    (l_vld_out),
        .step  (l_vld_out),
        .din   (l_old),
        .dout  (l_pack_out)
    );

    // =========================================================================
    // BLOCK 3: STAGE 3 ONLINE MAX (m_i_new), DIFF SUBTRACTORS & IN-PLACE BUFS
    // =========================================================================
    always_comb begin
        m_i_elem   = first_tile ? -8'sd128 : signed'(oml_q_b[m_sel*8 +: 8]);
        m_ij_elem  = signed'(m_ij_s3_vec[m_sel*8 +: 8]);
        m_new_elem = (m_ij_elem > m_i_elem) ? m_ij_elem : m_i_elem;
        m_i_new    = m_new_vld ? m_new_elem : -8'sd128;

        diff1      = (m_i_elem  == -8'sd128) ? 8'hFF : 8'(m_new_elem - m_i_elem);
        diff2      = (m_ij_elem == -8'sd128) ? 8'hFF : 8'(m_new_elem - m_ij_elem);
        m_new_clr  = clr_all || m_new_wr_vld;

        exp_addr_b = e_sel ? e2_byte : e1_byte;
    end

    pack_reg_16x8b u_mnew_pack_reg (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (m_new_clr),
        .we        (m_new_vld),
        .step      (m_new_vld),
        .init_byte (8'h80),
        .din       (8'(m_new_elem)),
        .m_old     (),
        .dout      (m_new_pack)
    );

    in_place_buf_128b u_buf_e1 (
        .clk       (clk),
        .clr       (clr_all),
        .diff_we   (diff_we),
        .ovw_en    (e1_ovw_en),
        .wr_ptr    (buf_wr_ptr),
        .rd_ptr    (lut_ptr),
        .diff_in   (diff1),
        .ovw_in    (exp_q_b),
        .dout_byte (e1_byte),
        .dout_vec  (e1_vec)
    );

    in_place_buf_128b u_buf_e2 (
        .clk       (clk),
        .clr       (clr_all),
        .diff_we   (diff_we),
        .ovw_en    (e2_ovw_en),
        .wr_ptr    (buf_wr_ptr),
        .rd_ptr    (lut_ptr),
        .diff_in   (diff2),
        .ovw_in    (exp_q_b),
        .dout_byte (e2_byte),
        .dout_vec  (e2_vec)
    );

    // =========================================================================
    // BLOCK 4: STAGE 3 DUAL-RESCALE (alpha, l_i_new) & 8-STAGE RECIPROCAL R_i
    // =========================================================================
    always_comb begin
        l_i_elem    = first_tile ? 16'd0 : oml_q_b[l_sel*16 +: 16];
        l_ij_elem   = oml_q_a[l_sel*16 +: 16];

        alpha_full  = (24'(l_i_elem)  * 24'(e1_byte) + 24'd64) >> 7;
        term2_full  = (24'(l_ij_elem) * 24'(e2_byte) + 24'd64) >> 7;
        alpha       = (alpha_full > 24'd65535) ? 16'hFFFF : alpha_full[15:0];
        term2_u16   = (term2_full > 24'd65535) ? 16'hFFFF : term2_full[15:0];
        l_sum_u17   = 17'(alpha) + 17'(term2_u16);
        l_new_elem  = (l_sum_u17 > 17'd65535) ? 16'hFFFF : l_sum_u17[15:0];

        e1          = l_new_vld ? e1_byte    : 8'd0;
        e2          = l_new_vld ? e2_byte    : 8'd0;
        l_i_new     = l_new_vld ? l_new_elem : 16'd0;
        l_new_clr   = clr_all || l_new_wr_vld;
        ri_pack_clr = clr_all || ri_wr_vld;
    end

    pack_reg_8x16b u_lnew_pack_reg (
        .clk   (clk),
        .rst_n (rst_n),
        .clr   (l_new_clr),
        .we    (l_new_vld),
        .step  (l_new_vld),
        .din   (l_new_elem),
        .dout  (l_new_pack)
    );

    pack_reg_8x16b u_alpha_pack_reg (
        .clk   (clk),
        .rst_n (rst_n),
        .clr   (l_new_clr),
        .we    (l_new_vld),
        .step  (l_new_vld),
        .din   (alpha),
        .dout  (alpha_pack)
    );

    recip_div_pipe u_recip_div (
        .clk       (clk),
        .rst_n     (rst_n),
        .clr       (clr_all),
        .in_valid  (l_new_vld),
        .l_new_in  (l_new_elem),
        .out_valid (ri_vld_out),
        .r_i_out   (R_i),
        .pipe_busy (ri_pipe_busy)
    );

    pack_reg_8x16b u_ri_pack_reg (
        .clk   (clk),
        .rst_n (rst_n),
        .clr   (ri_pack_clr),
        .we    (ri_vld_out),
        .step  (ri_vld_out),
        .din   (R_i),
        .dout  (ri_pack)
    );

    // =========================================================================
    // BLOCK 5: STAGE 4 STREAMING O_i_new = diag(R_i) * (diag(alpha)*O_i + e2*U_ij)
    // =========================================================================
    always_comb begin
        alpha_s17 = signed'({1'b0, alpha_row});
        ri_s17    = signed'({1'b0, ri_row});
        e2_s9     = signed'({1'b0, e2_row});

        for (int i = 0; i < 16; i++) begin
            o_i_lane_c[i] = first_tile ? 8'sd0 : signed'(oml_q_b[i*8 +: 8]);
            prod_coi_c[i] = 25'(alpha_s17) * 25'(o_i_lane_c[i]);
            if (prod_coi_c[i] > 25'sd8388607)       c_reg_w[i] = 24'sd8388607;
            else if (prod_coi_c[i] < -25'sd8388608) c_reg_w[i] = -24'sd8388608;
            else                                    c_reg_w[i] = prod_coi_c[i][23:0];
        end

        prod_eu_c = 30'(e2_s9) * 30'(u_raw_out);
        sh_eu_c   = (prod_eu_c + 30'sd64) >>> 7;
        if (sh_eu_c > 30'sd8388607)       d_ij_w = 24'sd8388607;
        else if (sh_eu_c < -30'sd8388608) d_ij_w = -24'sd8388608;
        else                              d_ij_w = sh_eu_c[23:0];

        for (int i = 0; i < 16; i++) begin
            d_lane_c[i]  = signed'(d_vec_384[i*24 +: 24]);
            sum_cd_c[i]  = 25'(signed'(c_vec[i])) + 25'(d_lane_c[i]);
            if (sum_cd_c[i] > 25'sd8388607)       b_reg_w[i] = 24'sd8388607;
            else if (sum_cd_c[i] < -25'sd8388608) b_reg_w[i] = -24'sd8388608;
            else                                  b_reg_w[i] = sum_cd_c[i][23:0];

            prod_rb_w[i] = 41'(ri_s17) * 41'(signed'(B[i]));
            sh_rb_c[i]   = (signed'(prod_rb_reg[i]) + 41'sd2097152) >>> 22;
            if (sh_rb_c[i] > 41'sd127)            o_new_pack_w[i*8 +: 8] = 8'sd127;
            else if (sh_rb_c[i] < -41'sd127)      o_new_pack_w[i*8 +: 8] = -8'sd127;
            else                                  o_new_pack_w[i*8 +: 8] = sh_rb_c[i][7:0];
        end

        o_i_new = o_vld_out ? signed'(o_new_stream_reg[o_out_sel*8 +: 8]) : 8'sd0;

        oml_wdata_a = o_wr_vld     ? o_new_pack :
                      ri_wr_vld    ? ri_pack    :
                      alpha_wr_vld ? alpha_pack : l_pack_out;

        oml_wdata_b = m_new_wr_vld ? m_new_pack :
                      e2_wr_vld    ? e2_vec     : l_new_pack;
    end

    d_pack_16x24b u_d_pack (
        .clk   (clk),
        .rst_n (rst_n),
        .clr   (d_clr),
        .we    (d_we),
        .din   (d_ij),
        .dout  (d_vec_384)
    );

    always_ff @(posedge clk) begin
        if (clr_all) begin
            alpha_row        <= 16'd0;
            ri_row           <= 16'd0;
            e2_row           <= 8'd0;
            d_ij             <= 24'sd0;
            o_new_pack       <= 128'd0;
            o_new_stream_reg <= 128'd0;
            for (int i = 0; i < 16; i++) begin
                c_vec[i]       <= 24'sd0;
                B[i]           <= 24'sd0;
                prod_rb_reg[i] <= 41'sd0;
            end
        end else begin
            if (ld_alpha_ri) begin
                alpha_row <= oml_q_a[s4_row_lsb[2:0]*16 +: 16];
                ri_row    <= oml_q_b[s4_row_lsb[2:0]*16 +: 16];
            end
            if (ld_e2)    e2_row           <= oml_q_a[s4_row_lsb*8 +: 8];
            if (en_d)     d_ij             <= d_ij_w;
            if (en_q)     o_new_pack       <= o_new_pack_w;
            if (o_wr_vld) o_new_stream_reg <= o_new_pack;

            for (int i = 0; i < 16; i++) begin
                if (en_c)  c_vec[i]       <= c_reg_w[i];
                if (en_b)  B[i]           <= b_reg_w[i];
                if (en_ri) prod_rb_reg[i] <= prod_rb_w[i];
            end
        end
    end

    // =========================================================================
    // SUBMODULE 4: SRAM_OML (160 x 128-bit = 2.50 KB, Shared Dual-Port)
    // =========================================================================
    SRAM_OML u_sram_oml (
        .clock     (clk),
        .address_a (oml_addr_a),
        .data_a    (oml_wdata_a),
        .rden_a    (oml_rden_a),
        .wren_a    (oml_wren_a),
        .q_a       (oml_q_a),
        .address_b (oml_mux_addr_b),
        .data_b    (oml_wdata_b),
        .rden_b    (oml_mux_rden_b),
        .wren_b    (oml_wren_b),
        .q_b       (oml_q_b)
    );

    // =========================================================================
    // SUBMODULE 5: CONTROLLER
    // =========================================================================
    online_softmax_ctrl u_ctrl (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (start),
        .tile_req     (tile_req),
        .decode_mode  (decode_mode),
        .causal_en    (causal_en),
        .q_len        (q_len),
        .kv_len       (kv_len),
        .vj_wren      (vj_wren),
        .vj_addr      (vj_addr),
        .vj_rdy       (vj_rdy),
        .ri_vld       (ri_vld_out),
        .ri_pipe_busy (ri_pipe_busy),
        .s1_k_done    (s1_k_done),
        .vld_out      (vld_out),
        .m_en         (m_en),
        .s_wr_vld     (s_wr_vld),
        .m_wr_vld     (m_wr_vld),
        .p_vld_out    (p_vld_out),
        .p_wr_vld     (p_wr_vld),
        .l_vld_out    (l_vld_out),
        .l_wr_vld     (l_wr_vld),
        .m_new_vld    (m_new_vld),
        .m_new_wr_vld (m_new_wr_vld),
        .e2_wr_vld    (e2_wr_vld),
        .l_new_vld    (l_new_vld),
        .l_new_wr_vld (l_new_wr_vld),
        .alpha_wr_vld (alpha_wr_vld),
        .ri_wr_vld    (ri_wr_vld),
        .o_vld_out    (o_vld_out),
        .o_wr_vld     (o_wr_vld),
        .tile_last    (tile_last),
        .all_done     (all_done),
        .qk_addr_a    (qk_addr_a),
        .qk_rden_a    (qk_rden_a),
        .qk_addr_b    (qk_addr_b),
        .qk_rden_b    (qk_rden_b),
        .qk_wren_b    (qk_wren_b),
        .spm_addr_a   (spm_addr_a),
        .spm_wren_a   (spm_wren_a),
        .spm_addr_b   (spm_addr_b),
        .spm_rden_b   (spm_rden_b),
        .spm_wren_b   (spm_wren_b),
        .oml_addr_a   (oml_addr_a),
        .oml_rden_a   (oml_rden_a),
        .oml_wren_a   (oml_wren_a),
        .oml_addr_b   (oml_addr_b),
        .oml_rden_b   (oml_rden_b),
        .oml_wren_b   (oml_wren_b),
        .pv_sel       (pv_sel),
        .dot_mode     (dot_mode),
        .dot_en       (dot_en),
        .dot_clr      (dot_clr),
        .mask_sel     (mask_sel),
        .p_col_sel    (p_col_sel),
        .exp_rden_a   (exp_rden_a),
        .l_clr        (l_clr),
        .m_sel        (m_sel),
        .diff_we      (diff_we),
        .buf_wr_ptr   (buf_wr_ptr),
        .lut_ptr      (lut_ptr),
        .e_sel        (e_sel),
        .exp_rden_b   (exp_rden_b),
        .e1_ovw_en    (e1_ovw_en),
        .e2_ovw_en    (e2_ovw_en),
        .l_sel        (l_sel),
        .ld_alpha_ri  (ld_alpha_ri),
        .ld_e2        (ld_e2),
        .s4_row_lsb   (s4_row_lsb),
        .en_c         (en_c),
        .en_d         (en_d),
        .d_we         (d_we),
        .d_clr        (d_clr),
        .en_b         (en_b),
        .en_ri        (en_ri),
        .en_q         (en_q),
        .o_out_sel    (o_out_sel),
        .clr_all_out  (clr_all)
    );

endmodule
