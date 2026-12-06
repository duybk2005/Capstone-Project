// =============================================================================
// Module      : recip_div_pipe
// Description : 8-Stage Radix-4 (2 bits/stage) Pipelined Restoring Divider
//               Computes R_i = min(floor(2^22 / l_new), 65535) in U1.15 format
// =============================================================================
`timescale 1ns / 1ps

module recip_div_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        clr,
    input  logic        in_valid,
    input  logic [15:0] l_new_in,
    output logic        out_valid,
    output logic [15:0] r_i_out,
    output logic        pipe_busy
);

    logic        zero_0;
    logic        ovf_0;
    logic [15:0] rem_init;

    always_comb begin
        zero_0   = (l_new_in == 16'd0);
        ovf_0    = (l_new_in != 16'd0) && (l_new_in <= 16'd64);
        rem_init = 16'd64;
    end

    logic [7:0]  vld_q,     vld_d;
    logic [7:0]  zero_q,    zero_d;
    logic [7:0]  ovf_q,     ovf_d;
    logic [15:0] rem_q      [0:7];
    logic [15:0] rem_d      [0:7];
    logic [15:0] div_q      [0:7];
    logic [15:0] div_d      [0:7];
    logic [15:0] quot_q     [0:7];
    logic [15:0] quot_d     [0:7];

    logic [15:0] r_in_c     [0:7];
    logic [15:0] d_in_c     [0:7];
    logic [15:0] q_in_c     [0:7];
    logic [15:0] r_mid_c    [0:7];
    logic [15:0] r_nxt_c    [0:7];
    logic [15:0] q_nxt_c    [0:7];
    logic [16:0] r_sh_hi_c  [0:7];
    logic [16:0] r_sh_lo_c  [0:7];
    logic [16:0] d_ext_c    [0:7];
    logic        bit_hi_c   [0:7];
    logic        bit_lo_c   [0:7];

    always_comb begin
        for (int s = 0; s < 8; s++) begin
            r_in_c[s]    = (s == 0) ? rem_init : rem_q[(s > 0) ? (s - 1) : 0];
            d_in_c[s]    = (s == 0) ? l_new_in : div_q[(s > 0) ? (s - 1) : 0];
            q_in_c[s]    = (s == 0) ? 16'd0    : quot_q[(s > 0) ? (s - 1) : 0];
            d_ext_c[s]   = {1'b0, d_in_c[s]};

            r_sh_hi_c[s] = {r_in_c[s], 1'b0};
            bit_hi_c[s]  = (r_sh_hi_c[s] >= d_ext_c[s]);
            r_mid_c[s]   = bit_hi_c[s] ? 16'(r_sh_hi_c[s] - d_ext_c[s]) : r_sh_hi_c[s][15:0];

            r_sh_lo_c[s] = {r_mid_c[s], 1'b0};
            bit_lo_c[s]  = (r_sh_lo_c[s] >= d_ext_c[s]);
            r_nxt_c[s]   = bit_lo_c[s] ? 16'(r_sh_lo_c[s] - d_ext_c[s]) : r_sh_lo_c[s][15:0];

            q_nxt_c[s]             = q_in_c[s];
            q_nxt_c[s][15 - (2*s)] = bit_hi_c[s];
            q_nxt_c[s][14 - (2*s)] = bit_lo_c[s];

            vld_d[s]  = (s == 0) ? in_valid : vld_q[(s > 0) ? (s - 1) : 0];
            zero_d[s] = (s == 0) ? zero_0   : zero_q[(s > 0) ? (s - 1) : 0];
            ovf_d[s]  = (s == 0) ? ovf_0    : ovf_q[(s > 0) ? (s - 1) : 0];
            rem_d[s]  = r_nxt_c[s];
            div_d[s]  = d_in_c[s];

            if (s == 7) begin
                if (zero_d[7])     quot_d[7] = 16'h0000;
                else if (ovf_d[7]) quot_d[7] = 16'hFFFF;
                else               quot_d[7] = q_nxt_c[7];
            end else begin
                quot_d[s] = q_nxt_c[s];
            end
        end

        out_valid = vld_q[7];
        r_i_out   = out_valid ? quot_q[7] : 16'd0;
        pipe_busy = (vld_q != 8'd0);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_q  <= 8'd0;
            zero_q <= 8'd0;
            ovf_q  <= 8'd0;
        end else if (clr) begin
            vld_q  <= 8'd0;
            zero_q <= 8'd0;
            ovf_q  <= 8'd0;
        end else begin
            vld_q  <= vld_d;
            zero_q <= zero_d;
            ovf_q  <= ovf_d;
        end
    end

    always_ff @(posedge clk) begin
        for (int s = 0; s < 8; s++) begin
            if (clr) begin
                rem_q[s]  <= 16'd0;
                div_q[s]  <= 16'd0;
                quot_q[s] <= 16'd0;
            end else if (vld_d[s]) begin
                rem_q[s]  <= rem_d[s];
                div_q[s]  <= div_d[s];
                quot_q[s] <= quot_d[s];
            end
        end
    end

endmodule
