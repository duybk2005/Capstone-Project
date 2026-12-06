// =============================================================================
// Module      : tb_accel_system
// Description : End-to-End Bit-Exact Self-Checking Testbench & Co-Sim Harness
//               for Tiny-Transformer Attention + SDRAM KV-Cache Accelerator.
//               Modes:
//                 1. Default Regression:
//                    - TC1: Multi-Tile + Partial-Tile Prefill (Head 0, N=40)
//                    - TC2: Live SDRAM KV-Cache Append Decode #1 (Head 0, past=40->41)
//                    - TC3: Live SDRAM KV-Cache Append Decode #2 (Head 0, past=41->42)
//                    - TC4: Multi-Head Isolation (Head 1 Prefill N=64 + Head 0 Decode #3)
//                 2. +COSIM Interactive Bridge (driven by Python nanoGPT):
//                    - Keeps SDRAM KV-Cache alive across Prefill & Decode steps.
// =============================================================================
`timescale 1ns / 1ps

package tb_accel_pkg;
    localparam int MAX_HEADS  = 16;
    localparam int MAX_TOKENS = 1024;
    localparam int D_HEAD     = 64;

    logic [7:0]        gold_exp_lut  [0:255];

    // Persistent Golden KV-Cache across steps (mirrors off-chip SDRAM KV-Cache)
    logic signed [7:0] gold_k_cache  [0:MAX_HEADS-1][0:MAX_TOKENS-1][0:D_HEAD-1];
    logic signed [7:0] gold_v_cache  [0:MAX_HEADS-1][0:MAX_TOKENS-1][0:D_HEAD-1];
    logic signed [7:0] step_q_buf    [0:MAX_TOKENS-1][0:D_HEAD-1];
    logic signed [7:0] step_k_buf    [0:MAX_TOKENS-1][0:D_HEAD-1];
    logic signed [7:0] step_v_buf    [0:MAX_TOKENS-1][0:D_HEAD-1];
    logic signed [7:0] gold_o_exp    [0:MAX_TOKENS-1][0:D_HEAD-1];

    // Host 128-bit Staging RAMs (4096 words = 1024 tokens x 4 words/token)
    logic [127:0]      host_q_ram    [0:4095];
    logic [127:0]      host_k_ram    [0:4095];
    logic [127:0]      host_v_ram    [0:4095];
    logic [127:0]      capt_o_ram    [0:4095];
endpackage

module tb_accel_system;
    import tb_accel_pkg::*;

    localparam real CLK_PERIOD = 10.0;

    // --- [GROUP 1: TB DRIVEN & MONITORS (ORANGE)] ---
    logic         clk;
    logic         rst_n;
    logic         accel_start;
    logic         decode_mode;
    logic         scale_en;
    logic [3:0]   head_id;
    logic [10:0]  past_len;
    logic [10:0]  new_len;

    logic [9:0]   tb_row_mon;
    logic [3:0]   tb_head_mon;
    logic [127:0] gold_o_pack_mon;
    int           total_words_checked;
    int           total_sdram_checked;
    int           total_errors;

    // --- [GROUP 2: CONTROL & HANDSHAKE SIGNALS (RED)] ---
    logic         accel_busy;
    logic         accel_done;
    logic         host_in_rden;
    logic         out_mon_vld;

    // --- [GROUP 3: DATA, ADDRESS & TELEMETRY BUSES (DODGERBLUE)] ---
    logic [1:0]   host_in_sel;
    logic [11:0]  host_in_addr;
    logic [127:0] host_in_rdata;
    logic [11:0]  out_mon_addr;
    logic [127:0] out_mon_data;

    logic [31:0]  perf_total_cycles;
    logic [31:0]  perf_kv_wr_cycles;
    logic [31:0]  perf_dma_rd_cycles;
    logic [31:0]  perf_o_wr_cycles;
    logic [31:0]  perf_compute_cycles;
    logic [31:0]  perf_sdram_rd_bytes;
    logic [31:0]  perf_sdram_wr_bytes;

    // Off-Chip SDRAM Physical Pins
    logic [12:0]  DRAM_ADDR;
    logic [1:0]   DRAM_BA;
    logic         DRAM_CAS_N;
    logic         DRAM_CKE;
    logic         DRAM_CS_N;
    wire  [15:0]  DRAM_DQ;
    logic [1:0]   DRAM_DQM;
    logic         DRAM_RAS_N;
    logic         DRAM_WE_N;
    logic         DRAM_CLK;

    // =========================================================================
    // 1. DUT & PARTNER SDRAM CHIP INSTANTIATIONS
    // =========================================================================
    accel_top u_dut (
        .clk                 (clk),
        .rst_n               (rst_n),
        .accel_start         (accel_start),
        .decode_mode         (decode_mode),
        .scale_en            (scale_en),
        .head_id             (head_id),
        .past_len            (past_len),
        .new_len             (new_len),
        .accel_busy          (accel_busy),
        .accel_done          (accel_done),
        .host_in_rden        (host_in_rden),
        .host_in_sel         (host_in_sel),
        .host_in_addr        (host_in_addr),
        .host_in_rdata       (host_in_rdata),
        .out_mon_vld         (out_mon_vld),
        .out_mon_addr        (out_mon_addr),
        .out_mon_data        (out_mon_data),
        .perf_total_cycles   (perf_total_cycles),
        .perf_kv_wr_cycles   (perf_kv_wr_cycles),
        .perf_dma_rd_cycles  (perf_dma_rd_cycles),
        .perf_o_wr_cycles    (perf_o_wr_cycles),
        .perf_compute_cycles (perf_compute_cycles),
        .perf_sdram_rd_bytes (perf_sdram_rd_bytes),
        .perf_sdram_wr_bytes (perf_sdram_wr_bytes),
        .DRAM_ADDR           (DRAM_ADDR),
        .DRAM_BA             (DRAM_BA),
        .DRAM_CAS_N          (DRAM_CAS_N),
        .DRAM_CKE            (DRAM_CKE),
        .DRAM_CS_N           (DRAM_CS_N),
        .DRAM_DQ             (DRAM_DQ),
        .DRAM_DQM            (DRAM_DQM),
        .DRAM_RAS_N          (DRAM_RAS_N),
        .DRAM_WE_N           (DRAM_WE_N),
        .DRAM_CLK            (DRAM_CLK)
    );

    sdram_sys_new_sdram_controller_0_test_component u_sdram_chip (
        .clk      (DRAM_CLK),
        .zs_addr  (DRAM_ADDR),
        .zs_ba    (DRAM_BA),
        .zs_cas_n (DRAM_CAS_N),
        .zs_cke   (DRAM_CKE),
        .zs_cs_n  (DRAM_CS_N),
        .zs_dq    (DRAM_DQ),
        .zs_dqm   (DRAM_DQM),
        .zs_ras_n (DRAM_RAS_N),
        .zs_we_n  (DRAM_WE_N)
    );

    // =========================================================================
    // 2. CLOCK & HOST 1-CYCLE STAGING RAM MODEL
    // =========================================================================
    logic sim_done = 1'b0;
    initial begin
        clk = 1'b0;
        while (!sim_done) #(CLK_PERIOD / 2.0) clk = ~clk;
    end

    always_ff @(posedge clk) begin
        if (host_in_rden) begin
            case (host_in_sel)
                2'd0:    host_in_rdata <= host_q_ram[host_in_addr];
                2'd1:    host_in_rdata <= host_k_ram[host_in_addr];
                default: host_in_rdata <= host_v_ram[host_in_addr];
            endcase
        end
        if (out_mon_vld) begin
            capt_o_ram[out_mon_addr] <= out_mon_data;
        end
    end

    // =========================================================================
    // 3. BIT-EXACT MULTI-TILE GOLDEN MODEL (MATCHES golden-quant SKILL 100%)
    // =========================================================================
    task automatic load_exp_lut();
        int          fd, code, addr;
        string       line;
        logic [7:0]  lut_byte;
        for (int i = 0; i < 256; i++) gold_exp_lut[i] = 8'd0;

        fd = $fopen("c:/Users/diego/OneDrive/Documents/STUDY_MATERIAL/Capstone/Summary/week4/system/rtl/sram_exp.mif", "r");
        if (fd == 0) fd = $fopen("sram_exp.mif", "r");
        if (fd == 0) begin
            $display("[FATAL] Cannot open sram_exp.mif!");
            $finish(1);
        end
        while (!$feof(fd)) begin
            void'($fgets(line, fd));
            if (line.len() > 0 && line[0] != "-" && line[0] != "[") begin
                code = $sscanf(line, " %h : %h;", addr, lut_byte);
                if (code == 2 && addr >= 0 && addr < 256) gold_exp_lut[addr] = lut_byte;
            end
        end
        $fclose(fd);
    endtask

    task automatic pack_step_rams(input int n_tok);
        logic [127:0] qw, kw, vw;
        for (int t = 0; t < n_tok; t++) begin
            for (int c = 0; c < 4; c++) begin
                qw = 128'd0;
                kw = 128'd0;
                vw = 128'd0;
                for (int ln = 0; ln < 16; ln++) begin
                    qw[ln*8 +: 8] = step_q_buf[t][c*16 + ln];
                    kw[ln*8 +: 8] = step_k_buf[t][c*16 + ln];
                    vw[ln*8 +: 8] = step_v_buf[t][c*16 + ln];
                end
                host_q_ram[(t << 2) | c] = qw;
                host_k_ram[(t << 2) | c] = kw;
                host_v_ram[(t << 2) | c] = vw;
            end
        end
    endtask

    task automatic compute_golden_tiled_step(
        input int h_id,
        input int p_len,
        input int n_len,
        input bit is_dec,
        input bit is_scaled
    );
        int                tot_kv, r_st, r_ed, qr, c_st, c_ed, kc, max_vcol;
        logic signed [7:0] m_i   [0:31];
        logic [15:0]       l_i   [0:31];
        logic signed [7:0] o_i   [0:31][0:63];
        logic signed [7:0] s_mat [0:31][0:31];
        logic signed [7:0] m_ij  [0:31];
        logic [7:0]        p_mat [0:31][0:31];
        logic [15:0]       l_ij  [0:31];
        int                acc, sh_s, diff_a, a_val, t2_val, lsum, r_val;
        longint            u_sum, c_val, d_val, b_val, pr_rb, sh_o;
        logic signed [7:0] m_new;
        logic [7:0]        e1_v, e2_v;

        // 1. Append step_k_buf / step_v_buf into persistent gold_k/v_cache
        for (int t = 0; t < n_len; t++) begin
            for (int d = 0; d < 64; d++) begin
                gold_k_cache[h_id][p_len + t][d] = step_k_buf[t][d];
                gold_v_cache[h_id][p_len + t][d] = step_v_buf[t][d];
            end
        end
        tot_kv = p_len + n_len;

        // 2. Outer Loop i (Br = 1 for Decode, 32 for Prefill)
        r_st = 0;
        while (r_st < (is_dec ? 1 : n_len)) begin
            qr = is_dec ? 1 : (((n_len - r_st) >= 32) ? 32 : (n_len - r_st));
            for (int r = 0; r < qr; r++) begin
                m_i[r] = -8'sd128;
                l_i[r] = 16'd0;
                for (int d = 0; d < 64; d++) o_i[r][d] = 8'sd0;
            end

            max_vcol = is_dec ? (tot_kv - 1) : (p_len + r_st + qr - 1);

            // Inner Loop j (Bc = 32)
            c_st = 0;
            while (c_st <= max_vcol) begin
                kc = ((tot_kv - c_st) >= 32) ? 32 : (tot_kv - c_st);

                // Stage 1: Q_i * K_j^T + Causal Mask + Rowmax
                for (int r = 0; r < qr; r++) begin
                    m_ij[r] = -8'sd128;
                    for (int c = 0; c < kc; c++) begin
                        if (!is_dec && ((c_st + c) > (p_len + r_st + r))) begin
                            s_mat[r][c] = -8'sd128;
                        end else begin
                            acc = 0;
                            for (int d = 0; d < 64; d++) begin
                                acc += int'(step_q_buf[r_st + r][d]) * int'(gold_k_cache[h_id][c_st + c][d]);
                            end
                            sh_s = is_scaled ? ((acc + 128) >>> 8) : ((acc + 16) >>> 5);
                            if (sh_s >  127)      s_mat[r][c] =  8'sd127;
                            else if (sh_s < -127) s_mat[r][c] = -8'sd127;
                            else                  s_mat[r][c] =  sh_s[7:0];
                        end
                        if (s_mat[r][c] > m_ij[r]) m_ij[r] = s_mat[r][c];
                    end
                end

                // Stage 2: Exp LUT P_ij & Rowsum l_ij
                for (int r = 0; r < qr; r++) begin
                    l_ij[r] = 16'd0;
                    for (int c = 0; c < kc; c++) begin
                        if (s_mat[r][c] == -8'sd128) begin
                            p_mat[r][c] = 8'd0;
                        end else begin
                            diff_a      = int'(8'(m_ij[r] - s_mat[r][c]));
                            p_mat[r][c] = gold_exp_lut[diff_a];
                        end
                        l_ij[r] = l_ij[r] + {8'd0, p_mat[r][c]};
                    end
                end

                // Stage 3 & Stage 4: Online Rescale + R_i + O_i_new
                for (int r = 0; r < qr; r++) begin
                    m_new = (m_i[r] >= m_ij[r]) ? m_i[r] : m_ij[r];
                    e1_v  = (m_i[r]  == -8'sd128) ? 8'd0 : gold_exp_lut[int'(8'(m_new - m_i[r]))];
                    e2_v  = (m_ij[r] == -8'sd128) ? 8'd0 : gold_exp_lut[int'(8'(m_new - m_ij[r]))];

                    a_val  = (int'(l_i[r])  * int'(e1_v) + 64) >> 7;
                    if (a_val > 65535) a_val = 65535;
                    t2_val = (int'(l_ij[r]) * int'(e2_v) + 64) >> 7;
                    if (t2_val > 65535) t2_val = 65535;
                    lsum   = a_val + t2_val;
                    if (lsum > 65535) lsum = 65535;

                    r_val  = (lsum == 0) ? 0 : ((1 << 22) / lsum);
                    if (r_val > 65535) r_val = 65535;

                    for (int d = 0; d < 64; d++) begin
                        u_sum = 0;
                        for (int k = 0; k < kc; k++) begin
                            u_sum += longint'(p_mat[r][k]) * longint'(gold_v_cache[h_id][c_st + k][d]);
                        end
                        c_val = longint'(a_val) * longint'(o_i[r][d]);
                        if (c_val >  8388607) c_val =  8388607;
                        if (c_val < -8388608) c_val = -8388608;

                        d_val = (longint'(e2_v) * u_sum + 64) >>> 7;
                        if (d_val >  8388607) d_val =  8388607;
                        if (d_val < -8388608) d_val = -8388608;

                        b_val = c_val + d_val;
                        if (b_val >  8388607) b_val =  8388607;
                        if (b_val < -8388608) b_val = -8388608;

                        pr_rb = longint'(r_val) * b_val;
                        sh_o  = (pr_rb + (longint'(1) <<< 21)) >>> 22;
                        if (sh_o >  127)      o_i[r][d] =  8'sd127;
                        else if (sh_o < -127) o_i[r][d] = -8'sd127;
                        else                  o_i[r][d] =  sh_o[7:0];
                    end

                    m_i[r] = m_new;
                    l_i[r] = 16'(lsum);
                end

                c_st += 32;
            end

            for (int r = 0; r < qr; r++) begin
                for (int d = 0; d < 64; d++) begin
                    gold_o_exp[r_st + r][d] = o_i[r][d];
                end
            end
            r_st += 32;
        end
    endtask

    function automatic logic [127:0] read_sdram_128b(input logic [24:0] base_addr);
        logic [127:0] w;
        for (int b = 0; b < 8; b++) begin
            w[b*16 +: 16] = u_sdram_chip.sdram_sys_new_sdram_controller_0_test_component_ram.mem_array[base_addr + b];
        end
        return w;
    endfunction

    task automatic run_hw_step_and_verify(
        input string tc_name,
        input int    h_id,
        input int    p_len,
        input int    n_len,
        input bit    is_dec,
        input bit    is_scaled,
        input bit    do_check
    );
        int           out_rows, case_errs;
        logic [127:0] exp_w, hw_mon_w, hw_dram_w;
        logic [24:0]  dram_o_addr;

        out_rows  = is_dec ? 1 : n_len;
        case_errs = 0;
        tb_head_mon = 4'(h_id);

        if (do_check) begin
            compute_golden_tiled_step(h_id, p_len, n_len, is_dec, is_scaled);
        end

        @(posedge clk);
        decode_mode <= is_dec;
        scale_en    <= is_scaled;
        head_id     <= 4'(h_id);
        past_len    <= 11'(p_len);
        new_len     <= 11'(n_len);
        accel_start <= 1'b1;

        wait (accel_done === 1'b1);
        @(posedge clk);
        accel_start <= 1'b0;
        // Allow SDRAM controller internal command FIFO to drain final write beats to pins
        repeat (40) @(posedge clk);

        if (do_check) begin
            for (int r = 0; r < out_rows; r++) begin
                tb_row_mon = 10'(r);
                for (int c = 0; c < 4; c++) begin
                    exp_w = 128'd0;
                    for (int ln = 0; ln < 16; ln++) begin
                        exp_w[ln*8 +: 8] = gold_o_exp[r][c*16 + ln];
                    end
                    gold_o_pack_mon = exp_w;

                    hw_mon_w    = capt_o_ram[(r << 2) | c];
                    dram_o_addr = {4'd0, 4'(h_id), 2'b11, 10'(r), 5'd0} + (c * 8);
                    hw_dram_w   = read_sdram_128b(dram_o_addr);

                    if (hw_mon_w !== exp_w) begin
                        if (total_errors < 20)
                            $display("[ERROR] %s Stream O[r=%0d,c=%0d]: HW=%032h != Exp=%032h",
                                     tc_name, r, c, hw_mon_w, exp_w);
                        case_errs++;
                        total_errors++;
                    end
                    if (hw_dram_w !== exp_w) begin
                        if (total_errors < 20)
                            $display("[ERROR] %s SDRAM O[r=%0d,c=%0d] @0x%07h: DRAM=%032h != Exp=%032h",
                                     tc_name, r, c, dram_o_addr, hw_dram_w, exp_w);
                        case_errs++;
                        total_errors++;
                    end
                    total_words_checked++;
                    total_sdram_checked++;
                end
            end

            $display("  [%s] head=%0d mode=%s past=%0d new=%0d | TotCyc=%0d (KV_Wr=%0d, DMA_Rd=%0d, Comp=%0d, O_Wr=%0d) | RdB=%0d WrB=%0d | Errs=%0d",
                     tc_name, h_id, is_dec ? "DECODE " : "PREFILL", p_len, n_len,
                     perf_total_cycles, perf_kv_wr_cycles, perf_dma_rd_cycles,
                     perf_compute_cycles, perf_o_wr_cycles,
                     perf_sdram_rd_bytes, perf_sdram_wr_bytes, case_errs);
        end
    endtask

    // =========================================================================
    // 4. INTERACTIVE PYTHON CO-SIMULATION TASK (+COSIM)
    // =========================================================================
    task automatic run_cosim_loop();
        int           req_fd, ack_fd, in_fd, out_fd, code;
        int           req_id, last_req_id;
        int           n_heads, is_dec_i, is_sc_i, p_len_i, n_len_i, out_rows;
        logic [127:0] q_w, k_w, v_w, dram_w;
        logic [24:0]  dram_o_addr;
        longint       sum_tot_cyc, sum_kv_cyc, sum_rd_cyc, sum_cmp_cyc, sum_owr_cyc;
        longint       sum_rd_b, sum_wr_b;

        last_req_id = 0;
        ack_fd = $fopen("cosim_ack.txt", "w");
        $fdisplay(ack_fd, "0 0 0 0 0 0 0 0");
        $fdisplay(ack_fd, "READY");
        $fclose(ack_fd);

        forever begin
            repeat (200) @(posedge clk);
            req_fd = $fopen("cosim_req.txt", "r");
            if (req_fd != 0) begin
                code = $fscanf(req_fd, "%d %d %d %d %d %d",
                               req_id, n_heads, is_dec_i, is_sc_i, p_len_i, n_len_i);
                $fclose(req_fd);

                if (code == 6 && req_id < 0) begin
                    $finish(0);
                end

                if (code == 6 && req_id > last_req_id) begin
                    last_req_id = req_id;
                    in_fd  = $fopen("cosim_qkv_in.hex", "r");
                    out_fd = $fopen("cosim_o_out.hex",  "w");
                    if (in_fd == 0 || out_fd == 0) begin
                        $display("[FATAL] COSIM file open failed");
                        $finish(1);
                    end

                    sum_tot_cyc = 0;
                    sum_kv_cyc  = 0;
                    sum_rd_cyc  = 0;
                    sum_cmp_cyc = 0;
                    sum_owr_cyc = 0;
                    sum_rd_b    = 0;
                    sum_wr_b    = 0;
                    out_rows    = (is_dec_i != 0) ? 1 : n_len_i;

                    for (int h = 0; h < n_heads; h++) begin
                        for (int w = 0; w < (n_len_i * 4); w++) begin
                            void'($fscanf(in_fd, "%h %h %h\n", q_w, k_w, v_w));
                            host_q_ram[w] = q_w;
                            host_k_ram[w] = k_w;
                            host_v_ram[w] = v_w;
                        end

                        run_hw_step_and_verify("COSIM", h, p_len_i, n_len_i, (is_dec_i != 0), (is_sc_i != 0), 1'b0);

                        sum_tot_cyc += perf_total_cycles;
                        sum_kv_cyc  += perf_kv_wr_cycles;
                        sum_rd_cyc  += perf_dma_rd_cycles;
                        sum_cmp_cyc += perf_compute_cycles;
                        sum_owr_cyc += perf_o_wr_cycles;
                        sum_rd_b    += perf_sdram_rd_bytes;
                        sum_wr_b    += perf_sdram_wr_bytes;

                        for (int r = 0; r < out_rows; r++) begin
                            for (int c = 0; c < 4; c++) begin
                                dram_o_addr = {4'd0, 4'(h), 2'b11, 10'(r), 5'd0} + (c * 8);
                                dram_w      = read_sdram_128b(dram_o_addr);
                                $fdisplay(out_fd, "%032h", dram_w);
                            end
                        end
                    end

                    $fclose(in_fd);
                    $fclose(out_fd);

                    ack_fd = $fopen("cosim_ack.txt", "w");
                    $fdisplay(ack_fd, "%0d %0d %0d %0d %0d %0d %0d %0d",
                              last_req_id, sum_tot_cyc, sum_kv_cyc, sum_rd_cyc,
                              sum_cmp_cyc, sum_owr_cyc, sum_rd_b, sum_wr_b);
                    $fdisplay(ack_fd, "DONE");
                    $fclose(ack_fd);
                end
            end
        end
    endtask

    // =========================================================================
    // 5. MAIN ENTRY POINT (STANDALONE REGRESSION OR +COSIM)
    // =========================================================================
    task automatic gen_deterministic_qkv(input int seed_tag, input int n_tok);
        for (int t = 0; t < n_tok; t++) begin
            for (int d = 0; d < 64; d++) begin
                step_q_buf[t][d] = signed'(8'(((t * 17 + d * 11 + seed_tag * 7)  % 95) - 47));
                step_k_buf[t][d] = signed'(8'(((t * 13 + d * 19 + seed_tag * 5)  % 95) - 47));
                step_v_buf[t][d] = signed'(8'(((t * 23 + d * 7  + seed_tag * 13) % 95) - 47));
            end
        end
        pack_step_rams(n_tok);
    endtask

    initial begin
        load_exp_lut();
        rst_n               = 1'b0;
        accel_start         = 1'b0;
        decode_mode         = 1'b0;
        scale_en            = 1'b1;
        head_id             = 4'd0;
        past_len            = 11'd0;
        new_len             = 11'd1;
        tb_row_mon          = 10'd0;
        tb_head_mon         = 4'd0;
        gold_o_pack_mon     = 128'd0;
        total_words_checked = 0;
        total_sdram_checked = 0;
        total_errors        = 0;

        // Release reset & wait 250 cycles for SDRAM power-up initialization
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (250) @(posedge clk);

        if ($test$plusargs("COSIM")) begin
            run_cosim_loop();
        end else begin
            $display("==========================================================================================");
            $display("  WEEK 4 FULL-SYSTEM RTL + SDRAM KV-CACHE MULTI-TILE VERIFICATION (@ 100 MHz)");
            $display("==========================================================================================");

            // TC1: Head 0 Multi-Tile + Partial-Tile Prefill (N=40 -> tiles 32 + 8)
            gen_deterministic_qkv(1, 40);
            run_hw_step_and_verify("TC1_PREFILL_N40", 0, 0, 40, 1'b0, 1'b1, 1'b1);

            // TC2: Head 0 Live Decode #1 (past=40, new=1 -> total_kv=41)
            gen_deterministic_qkv(2, 1);
            run_hw_step_and_verify("TC2_DECODE_T41 ", 0, 40, 1, 1'b1, 1'b1, 1'b1);

            // TC3: Head 0 Live Decode #2 (past=41, new=1 -> total_kv=42)
            gen_deterministic_qkv(3, 1);
            run_hw_step_and_verify("TC3_DECODE_T42 ", 0, 41, 1, 1'b1, 1'b1, 1'b1);

            // TC4a: Head 1 Full Multi-Tile Prefill (N=64 -> 2x2 tiles, tests Multi-Head SDRAM isolation)
            gen_deterministic_qkv(4, 64);
            run_hw_step_and_verify("TC4_H1_PREF_N64", 1, 0, 64, 1'b0, 1'b1, 1'b1);

            // TC4b: Resume Head 0 Live Decode #3 (past=42, new=1 -> proves Head 0 KV-Cache survived intact!)
            gen_deterministic_qkv(5, 1);
            run_hw_step_and_verify("TC5_H0_DEC_T43 ", 0, 42, 1, 1'b1, 1'b1, 1'b1);

            $display("==========================================================================================");
            if (total_errors == 0 && total_sdram_checked == ((40 + 1 + 1 + 64 + 1) * 4)) begin
                $display(" >>> ALL SYSTEM TESTS PASSED BIT-EXACT! (Checked %0d Stream + %0d SDRAM 128b words, 0 Errors) <<<",
                         total_words_checked, total_sdram_checked);
            end else begin
                $display(" >>> SYSTEM TEST FAILED! Total Errors = %0d <<<", total_errors);
            end
            $display("==========================================================================================");

            if ($test$plusargs("BATCH")) begin
                $finish(0);
            end else begin
                #(CLK_PERIOD * 5);
                sim_done = 1'b1;
            end
        end
    end

endmodule
