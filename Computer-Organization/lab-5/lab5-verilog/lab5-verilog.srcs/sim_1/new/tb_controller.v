`timescale 1ns / 1ps

module tb_controller;
    reg  [5:0] op;
    wire       regDst, aluSrc, regWrite, memRead, memWrite, extOp, branch;
    wire [1:0] memToReg;
    wire [2:0] aluOp;

    integer i;

    controller dut (
        .op       (op),
        .regDst   (regDst),
        .aluSrc   (aluSrc),
        .regWrite (regWrite),
        .memRead  (memRead),
        .memWrite (memWrite),
        .memToReg (memToReg),
        .extOp    (extOp),
        .branch   (branch),
        .aluOp    (aluOp)
    );

    task check_op;
        input [5:0] opcode;
        reg exp_regDst, exp_aluSrc, exp_regWrite, exp_memRead, exp_memWrite, exp_extOp, exp_branch;
        reg [1:0] exp_memToReg;
        reg [2:0] exp_aluOp;
        begin
            op = opcode;
            #10;
            exp_regDst   = 1'b0;
            exp_aluSrc   = 1'b0;
            exp_regWrite = 1'b0;
            exp_memRead  = 1'b0;
            exp_memWrite = 1'b0;
            exp_memToReg = 2'b00;
            exp_extOp    = 1'b0;
            exp_branch   = 1'b0;
            exp_aluOp    = 3'b000;
            case (opcode)
                6'b000000: begin // R-type
                    exp_regDst = 1'b1; exp_regWrite = 1'b1; exp_aluOp = 3'b000;
                end
                6'b100011: begin // lw
                    exp_aluSrc = 1'b1; exp_regWrite = 1'b1; exp_memRead = 1'b1;
                    exp_memToReg = 2'b10; exp_aluOp = 3'b001;
                end
                6'b101011: begin // sw
                    exp_aluSrc = 1'b1; exp_memWrite = 1'b1; exp_aluOp = 3'b001;
                end
                6'b000100: begin // beq
                    exp_branch = 1'b1; exp_aluOp = 3'b010;
                end
                6'b001111: begin // lui
                    exp_regWrite = 1'b1; exp_memToReg = 2'b01; exp_aluOp = 3'b011;
                end
                6'b001101: begin // ori
                    exp_aluSrc = 1'b1; exp_regWrite = 1'b1; exp_extOp = 1'b1; exp_aluOp = 3'b111;
                end
                default: ;
            endcase
            if ({regDst, aluSrc, regWrite, memRead, memWrite, memToReg, extOp, branch, aluOp} !==
                {exp_regDst, exp_aluSrc, exp_regWrite, exp_memRead, exp_memWrite, exp_memToReg, exp_extOp, exp_branch, exp_aluOp}) begin
                $fatal(1, "controller mismatch op=%b", opcode);
            end
        end
    endtask

    initial begin
        check_op(6'b000000); // R
        check_op(6'b100011); // lw
        check_op(6'b101011); // sw
        check_op(6'b000100); // beq
        check_op(6'b001111); // lui
        check_op(6'b001101); // ori
        check_op(6'b001000); // addi (unsupported)
        check_op(6'b000010); // j (unsupported)

        for (i = 0; i < 64; i = i + 1) begin
            check_op(i[5:0]);
        end

        $display("PASS tb_controller: 8 directed + all 64 opcodes verified");
        $finish;
    end
endmodule
