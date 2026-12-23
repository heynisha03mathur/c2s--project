#!/bin/sh
# Run from the sim/ folder: sh run_sweep.sh   (needs iverilog)
for P in 1 2 4 8 16 32; do
  iverilog -g2012 -P tb.P=$P -o a_$P ../rtl/tb.v ../rtl/mlp_accel.v && vvp a_$P | grep RESULT
done
