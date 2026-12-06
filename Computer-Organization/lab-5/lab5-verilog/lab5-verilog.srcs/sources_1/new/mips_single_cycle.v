`timescale 1ns / 1ps

module mips_single_cycle #(
    parameter INIT_FILE = "program.hex"
) (
    input  wire        clk,
    input  wire        rst,
    output reg  [31:0] pc,
    output wire [31:0] instr,
    output wire [31:0] aluResult,
    output wire [31:0] memWriteData,
    output wire [31:0] wbData,
    output wire        regWrite,
    output wire        memWrite,
    output wire        pcSrc
);
    wire [5:0]  op, func;
    wire [4:0]  rs, rt, rd, shamt;
    wire [15:0] imm;
    wire        regDst, aluSrc, memRead, extOp, branch, valid_instr, is_nop, zero;
    wire [1:0]  memToReg;
    wire [2:0]  aluOp, aluCtrl;

    wire [31:0] rd1, rd2, extImm, srcB, memReadData, luiImm;
    wire [4:0]  writeReg;
    wire [31:0] pcPlus4, pcBranch, pcNext;

    assign pcPlus4  = pc + 32'd4;
    assign pcBranch = pcPlus4 + {extImm[29:0], 2'b00};
    assign pcSrc    = branch & zero;
    assign pcNext   = pcSrc ? pcBranch : pcPlus4;

    always @(posedge clk or posedge rst) begin
        if (rst) pc <= 32'b0;
        else     pc <= pcNext;
    end

    imem #(.INIT_FILE(INIT_FILE)) u_imem (
        .addr (pc[7:2]),
        .rd   (instr)
    );

    instr_decoder u_dec (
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

    assign writeReg = regDst ? rd : rt;

    reg_file u_rf (
        .clk (clk),
        .rst (rst),
        .we3 (regWrite),
        .ra1 (rs),
        .ra2 (rt),
        .wa3 (writeReg),
        .wd3 (wbData),
        .rd1 (rd1),
        .rd2 (rd2)
    );

    assign extImm = extOp ? {16'b0, imm} : {{16{imm[15]}}, imm};
    assign srcB   = aluSrc ? extImm : rd2;

    mips_alu u_alu (
        .srcA      (rd1),
        .srcB      (srcB),
        .aluCtrl   (aluCtrl),
        .aluResult (aluResult),
        .zero      (zero)
    );

    assign memWriteData = rd2;

    dmem u_dmem (
        .clk       (clk),
        .rst       (rst),
        .memRead   (memRead),
        .memWrite  (memWrite),
        .addr      (aluResult),
        .writeData (memWriteData),
        .readData  (memReadData)
    );

    assign luiImm = {imm, 16'b0};
    assign wbData = (memToReg == 2'b10) ? memReadData :
                    (memToReg == 2'b01) ? luiImm : aluResult;
endmodule
