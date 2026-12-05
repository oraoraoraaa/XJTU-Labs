`timescale 1ns / 1ps

module instr_decoder (
    input  wire [31:0] instr,
    output wire [5:0]  op,
    output wire [4:0]  rs,
    output wire [4:0]  rt,
    output wire [4:0]  rd,
    output wire [4:0]  shamt,
    output wire [5:0]  func,
    output wire [15:0] imm,
    output wire        regDst,
    output wire        aluSrc,
    output wire        regWrite,
    output wire        memRead,
    output wire        memWrite,
    output wire [1:0]  memToReg,
    output wire        extOp,
    output wire        branch,
    output wire [2:0]  aluOp,
    output wire [2:0]  aluCtrl,
    output wire        is_nop,
    output wire        valid_instr
);
    assign op    = instr[31:26];
    assign rs    = instr[25:21];
    assign rt    = instr[20:16];
    assign rd    = instr[15:11];
    assign shamt = instr[10:6];
    assign func  = instr[5:0];
    assign imm   = instr[15:0];

    wire raw_regDst, raw_aluSrc, raw_regWrite, raw_memRead, raw_memWrite, raw_extOp, raw_branch;
    wire [1:0] raw_memToReg;
    wire [2:0] raw_aluOp, raw_aluCtrl;

    controller u_ctrl (
        .op       (op),
        .regDst   (raw_regDst),
        .aluSrc   (raw_aluSrc),
        .regWrite (raw_regWrite),
        .memRead  (raw_memRead),
        .memWrite (raw_memWrite),
        .memToReg (raw_memToReg),
        .extOp    (raw_extOp),
        .branch   (raw_branch),
        .aluOp    (raw_aluOp)
    );

    alu_ctrl u_alu_ctrl (
        .aluOp   (raw_aluOp),
        .func    (func),
        .aluCtrl (raw_aluCtrl)
    );

    wire is_addu = (op == 6'b000000) && (shamt == 5'b00000) && (func == 6'b100001);
    wire is_subu = (op == 6'b000000) && (shamt == 5'b00000) && (func == 6'b100011);
    wire is_ori  = (op == 6'b001101);
    wire is_lw   = (op == 6'b100011);
    wire is_sw   = (op == 6'b101011);
    wire is_beq  = (op == 6'b000100);
    wire is_lui  = (op == 6'b001111);

    assign is_nop = (instr == 32'h0000_0000);
    wire active_instr = is_addu | is_subu | is_ori | is_lw | is_sw | is_beq | is_lui;
    assign valid_instr = active_instr | is_nop;

    // Gate control outputs so nop and unsupported encodings produce no side effects.
    assign regDst   = active_instr ? raw_regDst   : 1'b0;
    assign aluSrc   = active_instr ? raw_aluSrc   : 1'b0;
    assign regWrite = active_instr ? raw_regWrite : 1'b0;
    assign memRead  = active_instr ? raw_memRead  : 1'b0;
    assign memWrite = active_instr ? raw_memWrite : 1'b0;
    assign memToReg = active_instr ? raw_memToReg : 2'b00;
    assign extOp    = active_instr ? raw_extOp    : 1'b0;
    assign branch   = active_instr ? raw_branch   : 1'b0;
    assign aluOp    = active_instr ? raw_aluOp    : 3'b000;
    assign aluCtrl  = active_instr ? raw_aluCtrl  : 3'b000;
endmodule
