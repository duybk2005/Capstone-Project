// =============================================================================
// Module      : d_pack_16x24b
// Description : 16-Slot x 24-bit (384-bit 1-D Vector) Packing Register for D
// =============================================================================
`timescale 1ns / 1ps

module d_pack_16x24b (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clr,
    input  logic               we,
    input  logic signed [23:0] din,
    output logic [383:0]       dout
);

    logic [3:0]   slot_ptr, slot_ptr_w, eff_slot;
    logic [383:0] pack_reg, pack_reg_w, base_reg;

    always_comb begin
        eff_slot   = clr ? 4'd0   : slot_ptr;
        base_reg   = clr ? 384'd0 : pack_reg;

        slot_ptr_w = we ? (eff_slot + 4'd1) : eff_slot;
        pack_reg_w = base_reg;
        if (we) begin
            pack_reg_w[eff_slot*24 +: 24] = din;
        end

        dout = pack_reg;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)          slot_ptr <= 4'd0;
        else if (clr || we)  slot_ptr <= slot_ptr_w;
    end

    always_ff @(posedge clk) begin
        if (clr || we) pack_reg <= pack_reg_w;
    end

endmodule
