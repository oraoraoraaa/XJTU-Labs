`timescale 1ns / 1ps

module tb_alu_ctrl;
    reg  [2:0]  aluOp;
    reg  [5:0]  func;
    wire [2:0]  aluCtrl;

    reg  [31:0] srcA, srcB;
    wire [31:0] aluResult;
    wire        zero;

    integer i, j, seed = 52799;

    alu_ctrl dut (
        .aluOp   (aluOp),
        .func    (func),
        .aluCtrl (aluCtrl)
    );

    mips_alu u_alu (
        .srcA      (srcA),
        .srcB      (srcB),
        .aluCtrl   (aluCtrl),
        .aluResult (aluResult),
        .zero      (zero)
    );

    task check_step;
        input [2:0]  in_aluOp;
        input [5:0]  in_func;
        input [31:0] in_a;
        input [31:0] in_b;
        reg   [2:0]  exp_ctrl;
        reg   [31:0] exp_res;
        begin
            aluOp = in_aluOp;
            func  = in_func;
            srcA  = in_a;
            srcB  = in_b;
            #10;

            case (in_aluOp)
                3'b001: exp_ctrl = 3'b010; // lw/sw
                3'b010: exp_ctrl = 3'b011; // beq
                3'b011: exp_ctrl = 3'b111; // lui
                3'b111: exp_ctrl = 3'b001; // ori
                3'b000: begin
                    if (in_func == 6'b100001)      exp_ctrl = 3'b010; // addu
                    else if (in_func == 6'b100011) exp_ctrl = 3'b011; // subu
                    else                           exp_ctrl = 3'b000;
                end
                default: exp_ctrl = 3'b000;
            endcase

            case (exp_ctrl)
                3'b000: exp_res = in_a & in_b;
                3'b001: exp_res = in_a | in_b;
                3'b010: exp_res = in_a + in_b;
                3'b011: exp_res = in_a - in_b;
                3'b111: exp_res = {in_b[15:0], 16'b0};
                default: exp_res = 32'b0;
            endcase

            if (aluCtrl !== exp_ctrl)
                $fatal(1, "aluCtrl mismatch aluOp=%b func=%b got=%b exp=%b", in_aluOp, in_func, aluCtrl, exp_ctrl);
            if (aluResult !== exp_res || zero !== (exp_res == 32'b0))
                $fatal(1, "ALU mismatch ctrl=%b a=%h b=%h got=%h exp=%h", aluCtrl, in_a, in_b, aluResult, exp_res);
        end
    endtask

    initial begin
        // Directed waveform sequence (0..80 ns)
        check_step(3'b001, 6'b000000, 32'h00000010, 32'h00000004); // lw
        check_step(3'b001, 6'b000000, 32'h00000010, 32'hfffffffc); // sw negative offset
        check_step(3'b010, 6'b000000, 32'h00000005, 32'h00000005); // beq equal
        check_step(3'b011, 6'b000000, 32'h00000000, 32'h00001234); // lui
        check_step(3'b111, 6'b000000, 32'h12340000, 32'h00008678); // ori
        check_step(3'b000, 6'b100001, 32'h7fffffff, 32'h00000001); // addu wrap
        check_step(3'b000, 6'b100011, 32'h00000000, 32'h00000001); // subu borrow
        check_step(3'b000, 6'b000000, 32'h12345678, 32'h00000000); // nop/other

        // Exhaustive 512 (aluOp, func) combinations
        for (i = 0; i < 8; i = i + 1) begin
            for (j = 0; j < 64; j = j + 1) begin
                check_step(i[2:0], j[5:0], 32'h13579bdf, 32'h2468ace0);
            end
        end

        // Additional directed wrap and 1000 random operand checks
        check_step(3'b000, 6'b100001, 32'hffffffff, 32'h00000001);
        for (i = 0; i < 1000; i = i + 1) begin
            srcA = $random(seed);
            srcB = $random(seed);
            case (i % 6)
                0: check_step(3'b000, 6'b100001, srcA, srcB);
                1: check_step(3'b000, 6'b100011, srcA, srcB);
                2: check_step(3'b111, 6'b000000, srcA, srcB);
                3: check_step(3'b001, 6'b000000, srcA, srcB);
                4: check_step(3'b010, 6'b000000, srcA, srcB);
                default: check_step(3'b011, 6'b000000, srcA, srcB);
            endcase
        end

        $display("PASS tb_alu_ctrl: 8 directed + 512 exhaustive (aluOp,func) + 1000 random ALU checks");
        $finish;
    end
endmodule
