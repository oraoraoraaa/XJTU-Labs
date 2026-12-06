`timescale 1ns / 1ps

module tb_instr_decoder;
    reg  [31:0] instr;
    wire [5:0]  op, func;
    wire [4:0]  rs, rt, rd, shamt;
    wire [15:0] imm;
    wire        regDst, aluSrc, regWrite, memRead, memWrite, extOp, branch, is_nop, valid_instr;
    wire [1:0]  memToReg;
    wire [2:0]  aluOp, aluCtrl;

    integer i, seed = 20261205;

    instr_decoder dut (
        .instr       (instr),
        .op          (op),
        .rs          (rs),
        .rt          (rt),
        .rd          (rd),
        .shamt       (shamt),
        .func        (func),
        .imm         (imm),
        .regDst      (regDst),
        .aluSrc      (aluSrc),
        .regWrite    (regWrite),
        .memRead     (memRead),
        .memWrite    (memWrite),
        .memToReg    (memToReg),
        .extOp       (extOp),
        .branch      (branch),
        .aluOp       (aluOp),
        .aluCtrl     (aluCtrl),
        .is_nop      (is_nop),
        .valid_instr (valid_instr)
    );

    task check_instr;
        input [31:0] word;
        reg [5:0]  e_op, e_func;
        reg [4:0]  e_rs, e_rt, e_rd, e_shamt;
        reg [15:0] e_imm;
        reg        e_regDst, e_aluSrc, e_regWrite, e_memRead, e_memWrite, e_extOp, e_branch;
        reg        e_is_nop, e_valid;
        reg [1:0]  e_memToReg;
        reg [2:0]  e_aluOp, e_aluCtrl;
        begin
            instr = word;
            #10;
            e_op    = word[31:26];
            e_rs    = word[25:21];
            e_rt    = word[20:16];
            e_rd    = word[15:11];
            e_shamt = word[10:6];
            e_func  = word[5:0];
            e_imm   = word[15:0];

            e_regDst   = 1'b0; e_aluSrc = 1'b0; e_regWrite = 1'b0;
            e_memRead  = 1'b0; e_memWrite = 1'b0; e_memToReg = 2'b00;
            e_extOp    = 1'b0; e_branch = 1'b0;
            e_aluOp    = 3'b000; e_aluCtrl = 3'b000;
            e_is_nop   = (word == 32'h0000_0000);
            e_valid    = e_is_nop;

            if (e_op == 6'b000000 && e_shamt == 5'b00000 && e_func == 6'b100001) begin
                e_regDst = 1'b1; e_regWrite = 1'b1; e_aluOp = 3'b000; e_aluCtrl = 3'b010; e_valid = 1'b1;
            end else if (e_op == 6'b000000 && e_shamt == 5'b00000 && e_func == 6'b100011) begin
                e_regDst = 1'b1; e_regWrite = 1'b1; e_aluOp = 3'b000; e_aluCtrl = 3'b011; e_valid = 1'b1;
            end else if (e_op == 6'b001101) begin
                e_aluSrc = 1'b1; e_regWrite = 1'b1; e_extOp = 1'b1; e_aluOp = 3'b111; e_aluCtrl = 3'b001; e_valid = 1'b1;
            end else if (e_op == 6'b100011) begin
                e_aluSrc = 1'b1; e_regWrite = 1'b1; e_memRead = 1'b1; e_memToReg = 2'b10; e_aluOp = 3'b001; e_aluCtrl = 3'b010; e_valid = 1'b1;
            end else if (e_op == 6'b101011) begin
                e_aluSrc = 1'b1; e_memWrite = 1'b1; e_aluOp = 3'b001; e_aluCtrl = 3'b010; e_valid = 1'b1;
            end else if (e_op == 6'b000100) begin
                e_branch = 1'b1; e_aluOp = 3'b010; e_aluCtrl = 3'b011; e_valid = 1'b1;
            end else if (e_op == 6'b001111) begin
                e_regWrite = 1'b1; e_memToReg = 2'b01; e_aluOp = 3'b011; e_aluCtrl = 3'b111; e_valid = 1'b1;
            end

            if ({op, rs, rt, rd, shamt, func, imm} !== {e_op, e_rs, e_rt, e_rd, e_shamt, e_func, e_imm})
                $fatal(1, "field split mismatch instr=%h", word);
            if ({regDst, aluSrc, regWrite, memRead, memWrite, memToReg, extOp, branch, aluOp, aluCtrl, is_nop, valid_instr} !==
                {e_regDst, e_aluSrc, e_regWrite, e_memRead, e_memWrite, e_memToReg, e_extOp, e_branch, e_aluOp, e_aluCtrl, e_is_nop, e_valid})
                $fatal(1, "decode mismatch instr=%h", word);
        end
    endtask

    initial begin
        // Directed waveform sequence (0..100 ns)
        check_instr(32'h00000000); // nop
        check_instr(32'h3c011234); // lui $1, 0x1234
        check_instr(32'h34218678); // ori $1, $1, 0x8678
        check_instr(32'h00432021); // addu $4, $2, $3
        check_instr(32'h00812823); // subu $5, $4, $1
        check_instr(32'hacc10004); // sw $1, 4($6)
        check_instr(32'h8cc70004); // lw $7, 4($6)
        check_instr(32'h11200002); // beq $9, $0, 2
        check_instr(32'h00020840); // sll $1, $2, 4 (unsupported R-type)
        check_instr(32'h20010005); // addi $1, $0, 5 (unsupported I-type)

        // Edge encodings: non-zero nop-like word and non-zero shamt R-type
        check_instr(32'h00200000);
        check_instr(32'h00432061);

        for (i = 0; i < 64; i = i + 1) begin
            check_instr({i[5:0], 26'h0221821});
            check_instr({6'b000000, 5'd2, 5'd3, 5'd1, 5'd0, i[5:0]});
        end
        for (i = 0; i < 32; i = i + 1) begin
            check_instr({6'b000000, 5'd2, 5'd3, 5'd1, i[4:0], 6'b100001});
            check_instr({6'b000000, 5'd2, 5'd3, 5'd1, i[4:0], 6'b100011});
        end
        for (i = 0; i < 2000; i = i + 1) begin
            check_instr($random(seed));
        end

        $display("PASS tb_instr_decoder: 10 directed + opcode/func/shamt sweeps + 2000 random 32-bit instructions");
        $finish;
    end
endmodule
