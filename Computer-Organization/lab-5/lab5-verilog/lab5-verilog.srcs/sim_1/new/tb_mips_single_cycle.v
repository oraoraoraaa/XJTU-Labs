`timescale 1ns / 1ps

module tb_mips_single_cycle;
    reg         clk = 1'b0;
    reg         rst;
    wire [31:0] pc, instr, aluResult, memWriteData, wbData;
    wire        regWrite, memWrite, pcSrc;

    // Scalar observation wires for clean waveform probing
    wire [31:0] r9_cnt  = dut.u_rf.rf[9];
    wire [31:0] r10_sum = dut.u_rf.rf[10];

    mips_single_cycle #(.INIT_FILE("program.hex")) dut (
        .clk          (clk),
        .rst          (rst),
        .pc           (pc),
        .instr        (instr),
        .aluResult    (aluResult),
        .memWriteData (memWriteData),
        .wbData       (wbData),
        .regWrite     (regWrite),
        .memWrite     (memWrite),
        .pcSrc        (pcSrc)
    );

    always #5 clk = ~clk;

    // Independent cycle-accurate golden architectural model
    reg [31:0] ref_rom  [0:63];
    reg [31:0] ref_rf   [0:31];
    reg [31:0] ref_dmem [0:63];
    reg [31:0] ref_pc;
    integer    cyc, k;

    reg [5:0]  m_op, m_func;
    reg [4:0]  m_rs, m_rt, m_rd, m_shamt, m_wa;
    reg [15:0] m_imm;
    reg [31:0] m_ext, m_a, m_b, m_alu, m_wb, m_next_pc;
    reg        m_we, m_mw, m_pcsrc;

    task check_state;
        begin
            if (pc !== ref_pc) $fatal(1, "PC mismatch got=%h exp=%h", pc, ref_pc);
            if (instr !== ref_rom[ref_pc[7:2]]) $fatal(1, "instr mismatch pc=%h", ref_pc);
            for (k = 0; k < 32; k = k + 1) begin
                if (dut.u_rf.rf[k] !== ref_rf[k])
                    $fatal(1, "rf[%0d] mismatch got=%h exp=%h", k, dut.u_rf.rf[k], ref_rf[k]);
            end
            for (k = 0; k < 64; k = k + 1) begin
                if (dut.u_dmem.ram[k] !== ref_dmem[k])
                    $fatal(1, "dmem[%0d] mismatch got=%h exp=%h", k, dut.u_dmem.ram[k], ref_dmem[k]);
            end
        end
    endtask

    task eval_and_step;
        reg [31:0] word;
        begin
            word    = ref_rom[ref_pc[7:2]];
            m_op    = word[31:26];
            m_rs    = word[25:21];
            m_rt    = word[20:16];
            m_rd    = word[15:11];
            m_shamt = word[10:6];
            m_func  = word[5:0];
            m_imm   = word[15:0];

            m_a     = (m_rs == 5'd0) ? 32'b0 : ref_rf[m_rs];
            m_b     = (m_rt == 5'd0) ? 32'b0 : ref_rf[m_rt];
            m_we    = 1'b0;
            m_mw    = 1'b0;
            m_pcsrc = 1'b0;
            m_wa    = m_rt;
            m_alu   = 32'b0;
            m_wb    = 32'b0;
            m_ext   = {{16{m_imm[15]}}, m_imm};

            if (m_op == 6'b000000 && m_shamt == 5'b00000 && m_func == 6'b100001) begin // addu
                m_alu = m_a + m_b; m_wb = m_alu; m_wa = m_rd; m_we = 1'b1;
            end else if (m_op == 6'b000000 && m_shamt == 5'b00000 && m_func == 6'b100011) begin // subu
                m_alu = m_a - m_b; m_wb = m_alu; m_wa = m_rd; m_we = 1'b1;
            end else if (m_op == 6'b001101) begin // ori
                m_ext = {16'b0, m_imm};
                m_alu = m_a | m_ext; m_wb = m_alu; m_wa = m_rt; m_we = 1'b1;
            end else if (m_op == 6'b100011) begin // lw
                m_alu = m_a + m_ext; m_wb = ref_dmem[m_alu[7:2]]; m_wa = m_rt; m_we = 1'b1;
            end else if (m_op == 6'b101011) begin // sw
                m_alu = m_a + m_ext; m_wb = m_alu; m_mw = 1'b1;
            end else if (m_op == 6'b000100) begin // beq
                m_alu = m_a - m_b; m_wb = m_alu; m_pcsrc = (m_alu == 32'b0);
            end else if (m_op == 6'b001111) begin // lui
                m_alu = {m_b[15:0], 16'b0}; m_wb = {m_imm, 16'b0}; m_wa = m_rt; m_we = 1'b1;
            end

            m_next_pc = m_pcsrc ? (ref_pc + 32'd4 + {m_ext[29:0], 2'b00}) : (ref_pc + 32'd4);

            #1;
            check_state;
            if (regWrite !== m_we || memWrite !== m_mw || pcSrc !== m_pcsrc)
                $fatal(1, "control mismatch at pc=%h", ref_pc);
            if (aluResult !== m_alu || memWriteData !== m_b || wbData !== m_wb)
                $fatal(1, "datapath mismatch at pc=%h", ref_pc);

            @(posedge clk);
            if (m_we && m_wa != 5'd0) ref_rf[m_wa] = m_wb;
            if (m_mw) ref_dmem[m_alu[7:2]] = m_b;
            ref_pc = m_next_pc;
            #1;
            check_state;
            @(negedge clk);
        end
    endtask

    initial begin
        for (k = 0; k < 64; k = k + 1) begin
            ref_rom[k]  = 32'b0;
            ref_dmem[k] = 32'b0;
        end
        for (k = 0; k < 32; k = k + 1) ref_rf[k] = 32'b0;
        $readmemh("program.hex", ref_rom);
        ref_pc = 32'b0;

        rst = 1'b1;
        #1;
        check_state;
        @(negedge clk);
        rst = 1'b0;

        for (cyc = 0; cyc < 30; cyc = cyc + 1) begin
            eval_and_step;
        end

        if (ref_rf[0]  !== 32'h00000000) $fatal(1, "$0 altered");
        if (ref_rf[1]  !== 32'h12348678) $fatal(1, "$1 mismatch");
        if (ref_rf[2]  !== 32'h7fffffff) $fatal(1, "$2 mismatch");
        if (ref_rf[4]  !== 32'h80000000) $fatal(1, "$4 addu wrap mismatch");
        if (ref_rf[5]  !== 32'h6dcb7988) $fatal(1, "$5 subu mismatch");
        if (ref_rf[7]  !== 32'h12348678) $fatal(1, "$7 lw(+4) mismatch");
        if (ref_rf[8]  !== 32'h6dcb7988) $fatal(1, "$8 lw(-4) mismatch");
        if (ref_rf[9]  !== 32'h00000000) $fatal(1, "$9 loop end mismatch");
        if (ref_rf[10] !== 32'h00000006) $fatal(1, "$10 loop sum mismatch");
        if (ref_rf[11] !== 32'h00000000) $fatal(1, "$11 branch skip failed");
        if (ref_dmem[3] !== 32'h6dcb7988) $fatal(1, "dmem[3] mismatch");
        if (ref_dmem[5] !== 32'h12348678) $fatal(1, "dmem[5] mismatch");
        if (ref_dmem[6] !== 32'h00000006) $fatal(1, "dmem[6] mismatch");

        $display("PASS tb_mips_single_cycle: 30 cycles, all 8 instructions (addu/subu/ori/lw/sw/beq/lui/nop) and architectural state verified");
        $finish;
    end
endmodule
