# cosim_250_full.tcl -- full flow for the final design (v6) at 250 MHz:
#   C simulation -> C synthesis -> C/RTL co-simulation
# Works on Windows or Linux with Vitis HLS 2023.1.
#
# Run from the project folder (the one with mobilenet_kernels.cpp):
#   Windows: open "Vitis HLS 2023.1 Command Prompt", cd to the folder, then
#            vitis_hls -f cosim_250_full.tcl
#   Linux:   vitis_hls -f cosim_250_full.tcl
#
# Put weights.bin, biases.bin, shifts.bin, image.bin, tf_logits.bin in the
# same folder to use the trained weights and the test image. Without them the
# testbench uses random weights; the latency is the same either way.
#
# Results:
#   C sim / co-sim pass/fail : the console (and vitis_hls.log)
#   synthesis report         : mobilenet_hls_250/opt_250MHz/syn/report/csynth.rpt
#   co-sim latency (cycles)  : mobilenet_hls_250/opt_250MHz/sim/report/mobilenet_top_cosim.rpt
# Expected (our run): co-sim PASS, latency 5,499,076 cycles (x 4 ns = 22.0 ms).

open_project -reset mobilenet_hls_250
set_top mobilenet_top

add_files mobilenet_kernels.cpp
add_files mobilenet_top.cpp
add_files mobilenet.h
add_files -tb tb_mobilenet.cpp
add_files -tb mobilenet_ref.cpp
add_files -tb mobilenet_ref.h
foreach f {weights.bin biases.bin shifts.bin image.bin tf_logits.bin} {
    if {[file exists $f]} {
        add_files -tb $f
        puts "INFO: using $f"
    } else {
        puts "INFO: $f not found (testbench will use random weights)"
    }
}

open_solution -reset "opt_250MHz" -flow_target vivado
set_part {xck26-sfvc784-2LV-c}
create_clock -period 4 -name default   ;# 4 ns = 250 MHz

csim_design                                  ;# must print ALL TESTS PASSED
csynth_design                                ;# ~1 minute
cosim_design -rtl verilog -trace_level none  ;# ~20+ minutes; no waveforms
exit
