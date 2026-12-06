// =============================================================================
// Module      : in_place_buf_128b
// Description : 128-bit (16 x 8-bit) In-Place Overwrite Buffer for Stage 3
// =============================================================================
`timescale 1ns / 1ps

module in_place_buf_128b (
    input  logic         clk,
    input  logic         clr,
    input  logic         diff_we,
    input  logic         ovw_en,
    input  logic [3:0]   wr_ptr,
    input  logic [3:0]   rd_ptr,
    input  logic [7:0]   diff_in,
    input  logic [7:0]   ovw_in,
    output logic [7:0]   dout_byte,
    output logic [127:0] dout_vec
);

    logic [127:0] buf_reg, buf_reg_w;

    always_comb begin
        buf_reg_w = buf_reg;
        if (diff_we) begin
            buf_reg_w[wr_ptr*8 +: 8] = diff_in;
        end else if (ovw_en) begin
            buf_reg_w[wr_ptr*8 +: 8] = ovw_in;
        end

        dout_byte = buf_reg[rd_ptr*8 +: 8];
        dout_vec  = buf_reg;
    end

    always_ff @(posedge clk) begin
        if (clr)                    buf_reg <= 128'd0;
        else if (diff_we || ovw_en) buf_reg <= buf_reg_w;
    end

endmodule
