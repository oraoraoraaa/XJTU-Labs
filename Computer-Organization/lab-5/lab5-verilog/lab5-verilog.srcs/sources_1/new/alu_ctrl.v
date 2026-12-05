`timescale 1ns / 1ps

module alu_ctrl (
    input  wire [2:0] aluOp,
    input  wire [5:0] func,
    output wire [2:0] aluCtrl
);
    wire m_lw_sw = (aluOp == 3'b001);
    wire m_beq   = (aluOp == 3'b010);
    wire m_lui   = (aluOp == 3'b011);
    wire m_ori   = (aluOp == 3'b111);
    wire m_addu  = (aluOp == 3'b000) && (func == 6'b100001);
    wire m_subu  = (aluOp == 3'b000) && (func == 6'b100011);

    assign aluCtrl[2] = m_lui;
    assign aluCtrl[1] = m_lw_sw | m_beq | m_lui | m_addu | m_subu;
    assign aluCtrl[0] = m_beq | m_lui | m_ori | m_subu;
endmodule
