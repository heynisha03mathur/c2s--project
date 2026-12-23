# Today and tomorrow (short steps)
## Sat 19 Dec
1. Clone the group repo, make a folder `radhika/`, copy this whole folder's contents in. Commit and push.
2. Install: Python packages (`pip install numpy scikit-learn`) and Icarus Verilog (Windows installer: bleyer.org/icarus, tick "add to PATH"; or `wsl --install` then `sudo apt install iverilog`).
3. Run the 4 commands in README "How to run". You should see 0 mismatches on all six lines.
4. Open `rtl/mlp_accel.v` and read the `S_L1` block: that is the whole idea (P multiplies per cycle).
## Sun 20 Dec
1. Change P in the sweep (try 3 or 64) and see the cycle count change.
2. Write 5 lines in README of what you understood in your own words (the paper needs your voice).
3. Optional: install Yosys and run `yosys -p "read_verilog rtl/mlp_accel.v; synth -top mlp_accel; stat"` for a cell count.
4. Push; share the folder link with your two teammates for collating.
