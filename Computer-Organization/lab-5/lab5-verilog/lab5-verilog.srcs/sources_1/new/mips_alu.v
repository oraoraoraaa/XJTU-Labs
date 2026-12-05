`timescale 1ns / 1ps

module mips_alu (
    input  wire [31:0] srcA,
    input  wire [31:0] srcB,
    input  wire [2:0]  aluCtrl,
    output reg  [31:0] aluResult,
    output wire        zero
);
    always @(*) begin
        case (aluCtrl)
            3'b000: aluResult = srcA & srcB;
            3'b001: aluResult = srcA | srcB;
            3'b010: aluResult = srcA + srcB;
            3'b011: aluResult = srcA - srcB;
            3'b111: aluResult = {srcB[15:0], 16'b0};
            default: aluResult = 32'b0;
        endcase
    end

    assign zero = (aluResult == 32'b0);
endmodule
