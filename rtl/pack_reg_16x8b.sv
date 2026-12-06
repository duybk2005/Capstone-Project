// =============================================================================
// Module      : pack_reg_16x8b
// Description : Zero-Stall 128-bit Packing Register (16 slots x 8-bit):
//               Collects 16 streaming 8-bit elements (S_ij, m_ij, P_ij, m_new)
//               into a 128-bit parallel vector.
// =============================================================================
`timescale 1ns / 1ps

module pack_reg_16x8b (
    input  logic               clk,
    input  logic               rst_n,

    // Control Inputs
    input  logic               clr,       // Reset slots to init_byte and slot_ptr to 0
    input  logic               we,        // Write din into active slot
    input  logic               step,      // Increment slot_ptr
    input  logic [7:0]         init_byte, // Clear fill byte value (8'h80 or 8'h00)

    // Data Input & Outputs
    input  logic [7:0]         din,
    output logic signed [7:0]  m_old,
    output logic [127:0]       dout
);

    // =========================================================================
    // BLOCK 1: 4-BIT SLOT POINTER (slot_ptr)
    // =========================================================================
    logic [3:0] slot_ptr, slot_ptr_w;

    always_comb begin
        case ({clr, step})
            2'b10:   slot_ptr_w = 4'd0;              // Clear only -> reset pointer to 0
            2'b11:   slot_ptr_w = 4'd1;              // Zero-stall clear + step -> slot 0 used, next is 1
            2'b01:   slot_ptr_w = slot_ptr + 4'd1;   // Normal step -> increment pointer
            default: slot_ptr_w = slot_ptr;          // Hold pointer
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)           slot_ptr <= 4'd0;
        else if (clr || step) slot_ptr <= slot_ptr_w;
    end

    // =========================================================================
    // BLOCK 2: 16 x 8-BIT PACKING REGISTER (pack_reg) & 16:1 READ MUX
    // =========================================================================
    logic [127:0] pack_reg, pack_reg_w;
    logic [7:0]   slot_rdata;

    always_comb begin
        slot_rdata = pack_reg[slot_ptr*8 +: 8];
        m_old      = clr ? signed'(init_byte) : signed'(slot_rdata);

        pack_reg_w = pack_reg;
        case ({clr, we})
            2'b10:   pack_reg_w = {16{init_byte}};
            2'b11:   pack_reg_w = { {15{init_byte}}, din };
            2'b01:   pack_reg_w[slot_ptr*8 +: 8] = din;
            default: pack_reg_w = pack_reg;
        endcase

        dout = pack_reg;
    end

    always_ff @(posedge clk) begin
        if (clr || we) pack_reg <= pack_reg_w;
    end

endmodule
