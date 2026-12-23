# Radhika's individual mini-project: int8 MAC-array accelerator for a digits MLP

Group topic: design of an accelerator for edge AI (Dr Neeraj Goel). This folder is a complete, self-contained, small version. Put it in the shared repo as `radhika/`.

## What it does
1. `python/train_quantize.py` trains a 64-32-10 MLP on the sklearn digits dataset (8x8 images), quantises it to int8 weights/activations with int32 accumulators, and exports hex files to `sim/`.
2. `rtl/mlp_accel.v` is a Verilog accelerator with **P parallel int8 MAC units**. Each cycle one input value is broadcast and every MAC multiplies it with its own weight for a different output neuron. Bias, ReLU, shift-requantise, clamp-to-int8 and argmax are in hardware.
3. `rtl/tb.v` runs 100 test images through the Verilog simulation and compares every prediction with the Python int8 model (bit-exact check).
4. `python/cpu_baseline.py` times the same int8 model on the laptop CPU.

## Workload profile
| Item | Value |
|---|---|
| Layers | 64 -> 32 (ReLU) -> 10 |
| MACs per image | 64x32 + 32x10 = **2368** |
| Parameters | 2368 weights (int8) + 42 biases (int32) = about 2.5 KB |
| Bit-widths | int8 weights and activations, int32 accumulator |
| Accuracy (test split) | float 97.1%, int8 97.3% |

## Results (simulated, 100 images, 0 mismatches vs software for every P)
| MAC units (P) | Cycles/image | Latency at 100 MHz | Speed-up vs P=1 | MAC utilisation |
|---|---|---|---|---|
| 1 | 2422 | 24.2 us | 1.0x | 98% |
| 2 | 1217 | 12.2 us | 2.0x | 97% |
| 4 | 631 | 6.3 us | 3.8x | 94% |
| 8 | 338 | 3.4 us | 7.2x | 88% |
| 16 | 175 | 1.75 us | 13.8x | 85% |
| 32 | 110 | 1.1 us | 22.0x | 67% |

Utilisation = 2368 / (cycles x P). It falls because the 10-neuron output layer cannot fill many MACs and each group of neurons costs one extra write-back cycle.

CPU baseline on the laptop (see `sim/cpu_baseline.txt`; numbers depend on the machine): numpy about 10 us/image, naive Python loop about 490 us/image. The accelerator figure assumes a 100 MHz clock; no synthesis was done, so the clock is an assumption, not a measured value.

## Limitations to state in the paper
- Simulation only; no synthesis, area or power numbers yet. Easy next step: run Yosys to get a cell count per P.
- Weights sit in on-chip arrays and the testbench loads the image directly, so memory-bandwidth cost is not modelled.
- One MAC unit per output neuron (output-stationary). Other dataflows (weight-stationary systolic array) are a good comparison for the group.

## How to run (Linux/WSL/macOS shell; on Windows use WSL or install Icarus Verilog)
```
pip install numpy scikit-learn
python python/train_quantize.py
cd sim
sh run_sweep.sh
python ../python/cpu_baseline.py
```
I built a small accelerator that runs a 64-32-10 neural network in int8.
P is the number of multipliers working at the same time.
More multipliers means fewer cycles: P=32 took 110 cycles against 2422 for P=1.
The speedup was 22 times, not 32 times, because some steps can't be split between workers.
Past P=32 there are no more neurons to share, so P=64 was no faster than P=32.
