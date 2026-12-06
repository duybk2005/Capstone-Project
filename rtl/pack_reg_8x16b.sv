// =============================================================================
// Module      : pack_reg_8x16b
// Description : Zero-Stall 128-bit Packing Register (8 slots x 16-bit):
//               Collects 8 streaming 16-bit elements (l_ij, l_i_new, alpha, R_i)
//               into a 128-bit parallel vector.
// =============================================================================
`timescale 1ns / 1ps

module pack_reg_8x16b (
    input  logic         clk,
    input  logic         rst_n,

    // Control Inputs
    input  logic         clr,
    input  logic         we,
    input  logic         step,

    // Data Input & Output
    input  logic [15:0]  din,
    output logic [127:0] dout
);

    logic [2:0]   slot_ptr, slot_ptr_w, eff_slot;
    logic [127:0] pack_reg, pack_reg_w, base_reg;

    always_comb begin
        eff_slot   = clr ? 3'd0   : slot_ptr;
        base_reg   = clr ? 128'd0 : pack_reg;

        slot_ptr_w = step ? (eff_slot + 3'd1) : eff_slot;
        pack_reg_w = base_reg;
        if (we) begin
            pack_reg_w[eff_slot*16 +: 16] = din;
        end

        dout = pack_reg;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)           slot_ptr <= 3'd0;
        else if (clr || step) slot_ptr <= slot_ptr_w;
    end

    always_ff @(posedge clk) begin
        if (clr || we) pack_reg <= pack_reg_w;
    end

endmodule
