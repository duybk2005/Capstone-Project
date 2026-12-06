// =============================================================================
// Module      : v_transpose_16x64
// Description : 16-Row x 64-Byte Hardware Transpose Buffer (MLAB Distributed RAM)
//               - Write Port: Row-major 128-bit bursts from Tile DMA
//                             wr_addr = {row[3:0], chunk[1:0]} (0..63)
//               - Read Port : Column-major 128-bit transposed vectors for V_j^T
//                             rd_col = 0..63 -> {row15[rd_col], ..., row0[rd_col]}
//               - Zero-pads lanes >= valid_rows to 8'h00 for partial tiles.
// =============================================================================
`timescale 1ns / 1ps

module v_transpose_16x64 (
    input  logic         clk,
    input  logic         wr_en,
    input  logic [5:0]   wr_addr,
    input  logic [127:0] wr_data,
    input  logic [4:0]   valid_rows,
    input  logic [5:0]   rd_col,
    output logic [127:0] rd_data
);

    logic [127:0] bank_rd_word [0:15];

    genvar g;
    generate
        for (g = 0; g < 16; g++) begin : gen_row_bank
            (* ramstyle = "MLAB" *) logic [127:0] row_mem [0:3];
            logic bank_we;

            always_comb begin
                bank_we         = wr_en && (wr_addr[5:2] == g[3:0]);
                bank_rd_word[g] = row_mem[rd_col[5:4]];
            end

            always_ff @(posedge clk) begin
                if (bank_we) begin
                    row_mem[wr_addr[1:0]] <= wr_data;
                end
            end
        end
    endgenerate

    always_comb begin
        for (int r = 0; r < 16; r++) begin
            if (5'(r) < valid_rows) begin
                rd_data[r*8 +: 8] = bank_rd_word[r][rd_col[3:0]*8 +: 8];
            end else begin
                rd_data[r*8 +: 8] = 8'h00;
            end
        end
    end

endmodule
