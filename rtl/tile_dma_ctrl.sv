// =============================================================================
// Module      : tile_dma_ctrl
// Description : Pure Control Path (3-Block FSM) for Tile DMA Engine.
// =============================================================================
`timescale 1ns / 1ps

module tile_dma_ctrl (
    input  logic clk,
    input  logic rst_n,

    input  logic start,
    input  logic dir,               // 0: SRAM -> DRAM, 1: DRAM -> SRAM
    output logic busy,
    output logic done,

    output logic sram_rden,
    output logic sram_wren,

    output logic av_chipselect,
    output logic av_read_n,
    output logic av_write_n,
    input  logic av_waitrequest,
    input  logic av_readdatavalid,

    input  logic words_zero,
    input  logic beat_last,
    input  logic word_last,
    input  logic req_done,
    input  logic resp_beat_last,
    input  logic resp_word_last,
    input  logic first_zero,

    output logic clr_dp,
    output logic en_init,
    output logic en_cyc,
    output logic en_lat,
    output logic en_shift_ld,
    output logic en_wr_beat,
    output logic en_wr_word,
    output logic en_rd_req,
    output logic en_pack,
    output logic en_rd_word
);

    typedef enum {
        IDLE,
        WR_REQ,
        WR_LOAD,
        WR_SEND,
        RD_PIPE,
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
                if (start && !words_zero) begin
                    if (!dir) next_state = WR_REQ;
                    else      next_state = RD_PIPE;
                end
            end

            WR_REQ: begin
                next_state = WR_LOAD;
            end

            WR_LOAD: begin
                next_state = WR_SEND;
            end

            WR_SEND: begin
                if (!av_waitrequest && beat_last) begin
                    if (word_last) next_state = DONE;
                    else           next_state = WR_REQ;
                end
            end

            RD_PIPE: begin
                if (av_readdatavalid && resp_beat_last && resp_word_last) begin
                    next_state = DONE;
                end
            end

            DONE: begin
                next_state = IDLE;
            end

            default: begin
                next_state = IDLE;
            end
        endcase
    end

    always_comb begin
        busy          = 1'b0;
        done          = 1'b0;
        sram_rden     = 1'b0;
        sram_wren     = 1'b0;
        av_chipselect = 1'b0;
        av_read_n     = 1'b1;
        av_write_n    = 1'b1;

        clr_dp        = 1'b0;
        en_init       = 1'b0;
        en_cyc        = 1'b0;
        en_lat        = 1'b0;
        en_shift_ld   = 1'b0;
        en_wr_beat    = 1'b0;
        en_wr_word    = 1'b0;
        en_rd_req     = 1'b0;
        en_pack       = 1'b0;
        en_rd_word    = 1'b0;

        case (state)
            IDLE: begin
                if (start && !words_zero) begin
                    en_init = 1'b1;
                end else begin
                    clr_dp  = 1'b1;
                end
            end

            WR_REQ: begin
                busy      = 1'b1;
                en_cyc    = 1'b1;
                sram_rden = 1'b1;
            end

            WR_LOAD: begin
                busy        = 1'b1;
                en_cyc      = 1'b1;
                en_shift_ld = 1'b1;
            end

            WR_SEND: begin
                busy          = 1'b1;
                en_cyc        = 1'b1;
                av_chipselect = 1'b1;
                av_write_n    = 1'b0;

                if (!av_waitrequest) begin
                    if (!beat_last) en_wr_beat = 1'b1;
                    else            en_wr_word = 1'b1;
                end
            end

            RD_PIPE: begin
                busy   = 1'b1;
                en_cyc = 1'b1;

                if (!req_done) begin
                    av_chipselect = 1'b1;
                    av_read_n     = 1'b0;
                    if (!av_waitrequest) begin
                        en_rd_req = 1'b1;
                    end
                end

                if (av_readdatavalid) begin
                    if (first_zero) en_lat = 1'b1;

                    if (!resp_beat_last) begin
                        en_pack    = 1'b1;
                    end else begin
                        sram_wren  = 1'b1;
                        en_rd_word = 1'b1;
                    end
                end
            end

            DONE: begin
                en_cyc = 1'b1;
                done   = 1'b1;
            end

            default: ;
        endcase
    end

endmodule
