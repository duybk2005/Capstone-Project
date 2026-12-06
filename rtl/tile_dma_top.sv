// =============================================================================
// Module      : tile_dma_top
// Description : Pure Port-Mapping Wrapper for Tile DMA Engine
// =============================================================================
`timescale 1ns / 1ps

module tile_dma_top (
    input  logic         clk,
    input  logic         rst_n,

    input  logic         start,
    input  logic         dir,
    input  logic [7:0]   sram_base_addr,
    input  logic [24:0]  dram_base_addr,
    input  logic [8:0]   num_words,
    output logic         busy,
    output logic         done,
    output logic [31:0]  total_cycles,
    output logic [15:0]  first_data_latency,

    output logic [7:0]   sram_rdaddr,
    output logic         sram_rden,
    input  logic [127:0] sram_q,
    output logic [7:0]   sram_wraddr,
    output logic         sram_wren,
    output logic [127:0] sram_wdata,

    output logic [24:0]  av_addr,
    output logic [1:0]   av_byteenable_n,
    output logic         av_chipselect,
    output logic [15:0]  av_writedata,
    output logic         av_read_n,
    output logic         av_write_n,
    input  logic [15:0]  av_readdata,
    input  logic         av_readdatavalid,
    input  logic         av_waitrequest
);

    logic words_zero;
    logic beat_last;
    logic word_last;
    logic req_done;
    logic resp_beat_last;
    logic resp_word_last;
    logic first_zero;

    logic clr_dp;
    logic en_init;
    logic en_cyc;
    logic en_lat;
    logic en_shift_ld;
    logic en_wr_beat;
    logic en_wr_word;
    logic en_rd_req;
    logic en_pack;
    logic en_rd_word;

    tile_dma_ctrl u_ctrl (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .dir              (dir),
        .busy             (busy),
        .done             (done),
        .sram_rden        (sram_rden),
        .sram_wren        (sram_wren),
        .av_chipselect    (av_chipselect),
        .av_read_n        (av_read_n),
        .av_write_n       (av_write_n),
        .av_waitrequest   (av_waitrequest),
        .av_readdatavalid (av_readdatavalid),
        .words_zero       (words_zero),
        .beat_last        (beat_last),
        .word_last        (word_last),
        .req_done         (req_done),
        .resp_beat_last   (resp_beat_last),
        .resp_word_last   (resp_word_last),
        .first_zero       (first_zero),
        .clr_dp           (clr_dp),
        .en_init          (en_init),
        .en_cyc           (en_cyc),
        .en_lat           (en_lat),
        .en_shift_ld      (en_shift_ld),
        .en_wr_beat       (en_wr_beat),
        .en_wr_word       (en_wr_word),
        .en_rd_req        (en_rd_req),
        .en_pack          (en_pack),
        .en_rd_word       (en_rd_word)
    );

    tile_dma_dp u_dp (
        .clk                (clk),
        .rst_n              (rst_n),
        .dir                (dir),
        .sram_base_addr     (sram_base_addr),
        .dram_base_addr     (dram_base_addr),
        .num_words          (num_words),
        .clr_dp             (clr_dp),
        .en_init            (en_init),
        .en_cyc             (en_cyc),
        .en_lat             (en_lat),
        .en_shift_ld        (en_shift_ld),
        .en_wr_beat         (en_wr_beat),
        .en_wr_word         (en_wr_word),
        .en_rd_req          (en_rd_req),
        .en_pack            (en_pack),
        .en_rd_word         (en_rd_word),
        .words_zero         (words_zero),
        .beat_last          (beat_last),
        .word_last          (word_last),
        .req_done           (req_done),
        .resp_beat_last     (resp_beat_last),
        .resp_word_last     (resp_word_last),
        .first_zero         (first_zero),
        .total_cycles       (total_cycles),
        .first_data_latency (first_data_latency),
        .sram_rdaddr        (sram_rdaddr),
        .sram_q             (sram_q),
        .sram_wraddr        (sram_wraddr),
        .sram_wdata         (sram_wdata),
        .av_addr            (av_addr),
        .av_byteenable_n    (av_byteenable_n),
        .av_writedata       (av_writedata),
        .av_readdata        (av_readdata)
    );

endmodule
