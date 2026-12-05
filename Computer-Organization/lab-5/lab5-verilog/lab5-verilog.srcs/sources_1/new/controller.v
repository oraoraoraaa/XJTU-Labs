`timescale 1ns / 1ps

module controller (
    input  wire [5:0] op,
    output wire       regDst,
    output wire       aluSrc,
    output wire       regWrite,
    output wire       memRead,
    output wire       memWrite,
    output wire [1:0] memToReg,
    output wire       extOp,
    output wire       branch,
    output wire [2:0] aluOp
);
    wire is_r   = (op == 6'b000000);
    wire is_lw  = (op == 6'b100011);
    wire is_sw  = (op == 6'b101011);
    wire is_beq = (op == 6'b000100);
    wire is_lui = (op == 6'b001111);
    wire is_ori = (op == 6'b001101);

    assign regDst   = is_r;
    assign aluSrc   = is_lw | is_sw | is_ori;
    assign regWrite = is_r | is_lw | is_lui | is_ori;
    assign memRead  = is_lw;
    assign memWrite = is_sw;
    assign memToReg = {is_lw, is_lui};
    // extOp=0: sign-extension (lw/sw/beq); extOp=1: zero-extension (ori).
    assign extOp    = is_ori;
    assign branch   = is_beq;
    assign aluOp    = {
        is_ori,
        (is_beq | is_lui | is_ori),
        (is_lw | is_sw | is_lui | is_ori)
    };
endmodule
