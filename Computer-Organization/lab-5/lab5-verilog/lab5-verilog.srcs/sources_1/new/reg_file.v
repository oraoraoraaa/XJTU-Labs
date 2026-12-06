`timescale 1ns / 1ps

module reg_file (
    input  wire        clk,
    input  wire        rst,
    input  wire        we3,
    input  wire [4:0]  ra1,
    input  wire [4:0]  ra2,
    input  wire [4:0]  wa3,
    input  wire [31:0] wd3,
    output wire [31:0] rd1,
    output wire [31:0] rd2
);
    reg [31:0] rf [0:31];
    integer i;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            for (i = 0; i < 32; i = i + 1) rf[i] <= 32'b0;
        end else if (we3 && (wa3 != 5'd0)) begin
            rf[wa3] <= wd3;
        end
    end

    assign rd1 = (ra1 == 5'd0) ? 32'b0 : rf[ra1];
    assign rd2 = (ra2 == 5'd0) ? 32'b0 : rf[ra2];
endmodule
