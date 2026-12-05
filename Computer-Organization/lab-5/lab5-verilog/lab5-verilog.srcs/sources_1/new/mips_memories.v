`timescale 1ns / 1ps

module imem #(
    parameter INIT_FILE = "program.hex"
) (
    input  wire [5:0]  addr,
    output wire [31:0] rd
);
    reg [31:0] rom [0:63];
    integer i;

    initial begin
        for (i = 0; i < 64; i = i + 1) rom[i] = 32'b0;
        $readmemh(INIT_FILE, rom);
    end

    assign rd = rom[addr];
endmodule

module dmem (
    input  wire        clk,
    input  wire        rst,
    input  wire        memRead,
    input  wire        memWrite,
    input  wire [31:0] addr,
    input  wire [31:0] writeData,
    output wire [31:0] readData
);
    reg [31:0] ram [0:63];
    integer i;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            for (i = 0; i < 64; i = i + 1) ram[i] <= 32'b0;
        end else if (memWrite) begin
            ram[addr[7:2]] <= writeData;
        end
    end

    assign readData = memRead ? ram[addr[7:2]] : 32'b0;
endmodule
