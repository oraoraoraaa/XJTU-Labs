# Lab 5: microarchitecture design and instruction decoding

All four XSim testbenches passed; actual summary: `output.txt`.
Open `lab5-verilog/lab5-verilog.xpr` in Vivado 2026.1, or source
`setup_lab5.tcl` and call `lab5_sim tb_mips_single_cycle`.
Run all tests from this directory using `.\run_all.ps1`.

RTL: `lab5-verilog/lab5-verilog.srcs/sources_1/new`.
Testbenches: `lab5-verilog/lab5-verilog.srcs/sim_1/new`.
The 64-word instruction memory image is `program.hex`; the runner copies it
into its simulation working directory. It is registered as a memory
initialization file in the Vivado project.

Implemented: main `controller`, `alu_ctrl`, 32-bit `instr_decoder` supporting
`{addu, subu, ori, lw, sw, beq, lui, nop}`, 32-bit `mips_alu`, 32x32 `reg_file`,
word-addressed `imem` and `dmem`, and complete single-cycle `mips_single_cycle`.
`nop` (`32'h00000000`) and unsupported instructions gate all control enables so
no registers or data memory are modified; `addu`/`subu` wrap without overflow
traps; `extOp=0` performs sign-extension (`lw`/`sw`/`beq`) while `extOp=1`
performs zero-extension (`ori`).

Six actual Vivado screenshots are in `lab-report/images`, numbered 0 through 5.
Saved WDB files and full logs are in `lab5-verilog/.verification`.
To view saved results, source `view_results.tcl` and call
`lab5_view 5-tb-cpu-beq-control` (or any other image stem).
Generated simulator files are ignored by the repository and can be regenerated.

The Chinese report is `lab-report/report.tex`, with figures, actual test output,
and embedded complete source. No LaTeX compilation or ZIP creation was performed.
