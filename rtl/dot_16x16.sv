// =============================================================================
// Module      : dot_16x16
// Description : Dual-Mode 16-Lane Parallel MAC + Adder Tree Dot-Product Unit
//               (#first_lat = 2).
//                 - dot_mode = 0 (Stage 1 Q*K^T): S2.5 (signed) x S2.5 (signed)
//                     * scale_en = 1: divide by sqrt(64)=8 -> (sum + 128) >>> 8
//                     * scale_en = 0: unscaled (GPT-Neo)   -> (sum +  16) >>> 5
//                 - dot_mode = 1 (Stage 4 P_ij * V_j^T): U1.7 (unsigned) x S2.5
//                                                     -> raw_out[20:0] (S8.12)
// =============================================================================
`timescale 1ns / 1ps

module dot_16x16 (
    input  logic                     clk,
    input  logic                     rst_n,

    // Control Inputs from Controller
    input  logic                     en,
    input  logic                     clr,
    input  logic                     dot_mode,  // 0: S2.5 x S2.5 | 1: U1.7 x S2.5
    input  logic                     scale_en,  // 1: /8 scaling  | 0: /1 unscaled

    // 16-Element Parallel Data Inputs (128-bit 1-D vector)
    input  logic [127:0]             a_in,
    input  logic [127:0]             b_in,

    // Outputs: Quantized S2.5 (Stage 1) & Full-Resolution 21-bit S8.12 (Stage 4)
    output logic signed [7:0]        acc_out,
    output logic signed [20:0]       raw_out
);

    // =========================================================================
    // BLOCK 1: PIPELINED CONTROL DELAY (STAGE 1 -> STAGE 2 SYNC)
    // =========================================================================
    logic en_d1,  en_d1_w;
    logic clr_d1, clr_d1_w;

    always_comb begin
        en_d1_w  = en;
        clr_d1_w = clr;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            en_d1  <= 1'b0;
            clr_d1 <= 1'b0;
        end else begin
            en_d1  <= en_d1_w;
            clr_d1 <= clr_d1_w;
        end
    end

    // =========================================================================
    // BLOCK 2: 16 PARALLEL 9x9 SIGNED MAC_UNITS (SUPPORTS SIGNED OR UNSIGNED A)
    // =========================================================================
    logic signed [15:0][16:0] prod_reg, prod_reg_w;
    logic signed [15:0][18:0] mac_acc,  mac_acc_w;
    logic signed [8:0]        op_a_c [0:15];
    logic signed [8:0]        op_b_c [0:15];

    always_comb begin
        for (int i = 0; i < 16; i++) begin
            op_a_c[i]     = dot_mode ? signed'({1'b0, a_in[i*8 +: 8]}) :
                                       signed'({a_in[i*8 + 7], a_in[i*8 +: 8]});
            op_b_c[i]     = signed'({b_in[i*8 + 7], b_in[i*8 +: 8]});
            prod_reg_w[i] = 17'(op_a_c[i]) * 17'(op_b_c[i]);
            mac_acc_w[i]  = (clr_d1 ? 19'sd0 : signed'(mac_acc[i])) + 19'(signed'(prod_reg[i]));
        end
    end

    // Wide datapath registers: no async rst_n to allow Cyclone V DSP inference
    always_ff @(posedge clk) begin
        for (int i = 0; i < 16; i++) begin
            if (en)    prod_reg[i] <= prod_reg_w[i];
            if (en_d1) mac_acc[i]  <= mac_acc_w[i];
        end
    end

    // =========================================================================
    // BLOCK 3: 16-INPUT ADDER TREE + ROUNDING & SYMMETRIC SATURATION TO S2.5
    // =========================================================================
    logic signed [7:0][19:0] sum_l1;
    logic signed [3:0][20:0] sum_l2;
    logic signed [1:0][21:0] sum_l3;
    logic signed [22:0]      tree_sum;
    logic signed [22:0]      rounded_val;
    logic signed [22:0]      shifted_val;

    always_comb begin
        for (int i = 0; i < 8; i++) sum_l1[i] = 20'(signed'(mac_acc[2*i])) + 20'(signed'(mac_acc[2*i+1]));
        for (int i = 0; i < 4; i++) sum_l2[i] = 21'(signed'(sum_l1[2*i]))  + 21'(signed'(sum_l1[2*i+1]));
        for (int i = 0; i < 2; i++) sum_l3[i] = 22'(signed'(sum_l2[2*i]))  + 22'(signed'(sum_l2[2*i+1]));
        tree_sum = 23'(signed'(sum_l3[0])) + 23'(signed'(sum_l3[1]));

        // Full-resolution 21-bit signed output (S8.12) for Stage 4 P_ij * V_j^T
        raw_out     = tree_sum[20:0];

        // Round-to-Nearest-Up and Arithmetic Right-Shift to S2.5
        rounded_val = scale_en ? (tree_sum + 23'sd128) : (tree_sum + 23'sd16);
        shifted_val = scale_en ? (rounded_val >>> 8)   : (rounded_val >>> 5);

        if (shifted_val > 23'sd127)       acc_out = 8'sd127;
        else if (shifted_val < -23'sd127) acc_out = -8'sd127;
        else                              acc_out = shifted_val[7:0];
    end

endmodule
