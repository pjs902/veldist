#!/bin/bash
# Regenerate plots 01-08 (and 01b) (PNG + npz in ../plots/), the Calamida/Renuka comparisons and the 3D report.
# The printed numbers of all scripts are collected in ../plots/plot_numbers.txt.  Run from numdens/mge/scripts:  bash run_all_plots.sh
cd "$(dirname "$0")"; out=../plots/plot_numbers.txt; : > "$out"
for f in 0[1-8]*.py report_3d.py calamida20_compare.py renuka_compare.py; do
  echo "===== $f" >> "$out"; conda run -n main python "$f" >> "$out" 2>&1 || { echo "FAILED $f"; exit 1; }
done
