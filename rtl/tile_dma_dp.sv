// =============================================================================
// Module      : tile_dma_dp
// Description : Pure Datapath for Tile DMA Engine (128-bit SRAM <-> 16-bit DRAM)
// =============================================================================
`timescale 1ns / 1ps

module tile_dma_dp (
    input  logic         clk,
    input  logic         rst_n,

    input  logic         dir,
    input  logic [7:0]   sram_base_addr,
    input  logic [24:0]  dram_base_addr,
    input  logic [8:0]   num_words,

    input  logic         clr_dp,
    input  logic         en_init,
    input  logic         en_cyc,
    input  logic         en_lat,
    input  logic         en_shift_ld,
    input  logic         en_wr_beat,
    input  logic         en_wr_word,
    input  logic         en_rd_req,
    input  logic         en_pack,
    input  logic         en_rd_word,

    output logic         words_zero,
    output logic         beat_last,
    output logic         word_last,
    output logic         req_done,
    output logic         resp_beat_last,
    output logic         resp_word_last,
    output logic         first_zero,

    output logic [31:0]  total_cycles,
    output logic [15:0]  first_data_latency,

    output logic [7:0]   sram_rdaddr,
    input  logic [127:0] sram_q,
    output logic [7:0]   sram_wraddr,
    output logic [127:0] sram_wdata,

    output logic [24:0]  av_addr,
    output logic [1:0]   av_byteenable_n,
    output logic [15:0]  av_writedata,
    input  logic [15:0]  av_readdata
);

    logic [7:0]   sram_addr,     sram_addr_w;
    logic [24:0]  dram_addr,     dram_addr_w;
    logic [8:0]   words_cfg,     words_cfg_w;
    logic [8:0]   word_cnt,      word_cnt_w;
    logic [2:0]   beat_cnt,      beat_cnt_w;

    logic [11:0]  req_total,     req_total_w;
    logic [11:0]  req_cnt,       req_cnt_w;
    logic         req_open,      req_open_w;

    logic [2:0]   resp_beat_cnt, resp_beat_cnt_w;
    logic [8:0]   resp_word_cnt, resp_word_cnt_w;
    logic         got_first,     got_first_w;

    logic [31:0]  cyc_cnt,       cyc_cnt_w;
    logic [15:0]  first_lat,     first_lat_w;

    logic [127:0] shift_reg,     shift_reg_w;
    logic [111:0] pack_reg,      pack_reg_w;

    logic [7:0]   sram_addr_inc_w;
    logic         en_sram_addr_w;
    logic [24:0]  dram_addr_inc_w;
    logic         en_dram_addr_w;
    logic [8:0]   word_cnt_inc_w;
    logic [2:0]   beat_cnt_inc_w;
    logic         clr_beat_cnt_w;
    logic [11:0]  req_cnt_inc_w;
    logic         req_last_w;
    logic         en_req_open_w;
    logic [2:0]   resp_beat_inc_w;
    logic         clr_resp_beat_w;
    logic [8:0]   resp_word_inc_w;
    logic [127:0] shift_next_w;
    logic         en_shift_w;

    always_comb begin
        words_zero      = (num_words == 9'd0);
        words_cfg_w     = num_words;
        req_total_w     = {num_words, 3'b000};

        sram_addr_inc_w = sram_addr + 8'd1;
        sram_addr_w     = en_init ? sram_base_addr : sram_addr_inc_w;
        en_sram_addr_w  = en_init | en_wr_word | en_rd_word;

        dram_addr_inc_w = dram_addr + 25'd1;
        dram_addr_w     = en_init ? dram_base_addr : dram_addr_inc_w;
        en_dram_addr_w  = en_init | en_wr_beat | en_wr_word | en_rd_req;

        beat_cnt_inc_w  = beat_cnt + 3'd1;
        beat_cnt_w      = beat_cnt_inc_w;
        clr_beat_cnt_w  = en_init | en_wr_word;
        beat_last       = (beat_cnt == 3'd7);

        word_cnt_inc_w  = word_cnt + 9'd1;
        word_cnt_w      = word_cnt_inc_w;
        word_last       = (word_cnt_inc_w == words_cfg);

        req_cnt_inc_w   = req_cnt + 12'd1;
        req_cnt_w       = req_cnt_inc_w;
        req_last_w      = (req_cnt_inc_w == req_total);
        req_open_w      = en_init ? dir : ~req_last_w;
        en_req_open_w   = en_init | en_rd_req;
        req_done        = ~req_open;

        resp_beat_inc_w = resp_beat_cnt + 3'd1;
        resp_beat_cnt_w = resp_beat_inc_w;
        clr_resp_beat_w = en_init | en_rd_word;
        resp_beat_last  = (resp_beat_cnt == 3'd7);

        resp_word_inc_w = resp_word_cnt + 9'd1;
        resp_word_cnt_w = resp_word_inc_w;
        resp_word_last  = (resp_word_inc_w == words_cfg);

        cyc_cnt_w       = cyc_cnt + 32'd1;
        first_zero      = ~got_first;
        got_first_w     = 1'b1;
        first_lat_w     = cyc_cnt[15:0] + 16'd1;

        shift_next_w    = {16'd0, shift_reg[127:16]};
        shift_reg_w     = en_shift_ld ? sram_q : shift_next_w;
        en_shift_w      = en_shift_ld | en_wr_beat;
        pack_reg_w      = {av_readdata, pack_reg[111:16]};

        total_cycles       = cyc_cnt;
        first_data_latency = first_lat;

        sram_rdaddr        = sram_addr;
        sram_wraddr        = sram_addr;
        sram_wdata         = {av_readdata, pack_reg};

        av_addr            = dram_addr;
        av_byteenable_n    = 2'b00;
        av_writedata       = shift_reg[15:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sram_addr     <= 8'd0;
            dram_addr     <= 25'd0;
            words_cfg     <= 9'd0;
            word_cnt      <= 9'd0;
            beat_cnt      <= 3'd0;
            req_total     <= 12'd0;
            req_cnt       <= 12'd0;
            req_open      <= 1'b0;
            resp_beat_cnt <= 3'd0;
            resp_word_cnt <= 9'd0;
            got_first     <= 1'b0;
            cyc_cnt       <= 32'd0;
            first_lat     <= 16'd0;
        end else begin
            if (en_sram_addr_w) sram_addr <= sram_addr_w;
            if (en_dram_addr_w) dram_addr <= dram_addr_w;

            if (en_init) begin
                words_cfg <= words_cfg_w;
                req_total <= req_total_w;
            end

            if (en_init)            word_cnt <= 9'd0;
            else if (en_wr_word)    word_cnt <= word_cnt_w;

            if (clr_beat_cnt_w)     beat_cnt <= 3'd0;
            else if (en_wr_beat)    beat_cnt <= beat_cnt_w;

            if (en_init)            req_cnt <= 12'd0;
            else if (en_rd_req)     req_cnt <= req_cnt_w;

            if (en_req_open_w)      req_open <= req_open_w;

            if (clr_resp_beat_w)    resp_beat_cnt <= 3'd0;
            else if (en_pack)       resp_beat_cnt <= resp_beat_cnt_w;

            if (en_init)            resp_word_cnt <= 9'd0;
            else if (en_rd_word)    resp_word_cnt <= resp_word_cnt_w;

            if (en_init)            got_first <= 1'b0;
            else if (en_lat)        got_first <= got_first_w;

            if (en_init)            cyc_cnt <= 32'd0;
            else if (en_cyc)        cyc_cnt <= cyc_cnt_w;

            if (en_init)            first_lat <= 16'd0;
            else if (en_lat)        first_lat <= first_lat_w;
        end
    end

    always_ff @(posedge clk) begin
        if (clr_dp)          shift_reg <= 128'd0;
        else if (en_shift_w) shift_reg <= shift_reg_w;

        if (clr_dp)          pack_reg  <= 112'd0;
        else if (en_pack)    pack_reg  <= pack_reg_w;
    end

endmodule
