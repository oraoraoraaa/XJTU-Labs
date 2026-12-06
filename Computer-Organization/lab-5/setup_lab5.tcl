# In the existing Vivado project's Tcl Console:
# source D:/Local/Github/XJTU-Labs/Computer-Organization/lab-5/setup_lab5.tcl
set lab5_dir [file normalize [file join [file dirname [info script]] lab5-verilog]]
foreach f [glob -directory $lab5_dir/lab5-verilog.srcs/sources_1/new *.v] {
    if {[llength [get_files -quiet $f]] == 0} {add_files -fileset sources_1 $f}
}
foreach f [glob -directory $lab5_dir/lab5-verilog.srcs/sim_1/new *.v] {
    if {[llength [get_files -quiet $f]] == 0} {add_files -fileset sim_1 $f}
}
add_files -norecurse -fileset sources_1 $lab5_dir/lab5-verilog.srcs/sources_1/new/program.hex
set_property file_type {Memory Initialization Files} [get_files */program.hex]
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

proc lab5_sim {top} {
    catch {close_sim}
    set_property top $top [get_filesets sim_1]
    set_property xsim.simulate.runtime 0ns [get_filesets sim_1]
    update_compile_order -fileset sim_1
    launch_simulation -simset sim_1 -mode behavioral
    log_wave -r /
    run all
}
puts {Lab 5 sources loaded. Example: lab5_sim tb_mips_single_cycle}
