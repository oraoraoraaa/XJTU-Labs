set lab5_dir [file normalize [file join [file dirname [info script]] lab5-verilog]]
proc lab5_view {name} {
 global lab5_dir
 set tops [dict create 0-tb-controller tb_controller 1-tb-alu-ctrl tb_alu_ctrl 2-tb-instr-decoder tb_instr_decoder 3-tb-cpu-alu-imm tb_mips_single_cycle 4-tb-cpu-mem-lw-sw tb_mips_single_cycle 5-tb-cpu-beq-control tb_mips_single_cycle]
 set top [dict get $tops $name]
 catch {close_sim}
 open_wave_database -noautoloadwcfg $lab5_dir/.verification/$top.wdb
 open_wave_config $lab5_dir/lab5-verilog.srcs/sim_1/wave/$name.wcfg
}
