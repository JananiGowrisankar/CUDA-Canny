#!/usr/bin/env bash
# Builds the program, runs it on all images and collects proof of execution.
# Put your own photos (jpg/png/tiff) in photos/ to include them in the run.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf results
mkdir -p results

{
  date
  nvidia-smi
  nvcc --version
} 2>&1 | tee results/environment.log

make clean
make 2>&1 | tee results/build.log

python3 scripts/make_test_images.py --out data
if [ -d photos ]; then
  python3 scripts/convert_images.py to-pnm photos data
fi

# Full comparison: CPU against tiled GPU hysteresis.
./canny --input data --output results/edges \
  --csv results/timings_tiled.csv --hysteresis tiled 2>&1 |
  tee results/run_tiled.log

# Same images with the naive sweep, for the before/after comparison.
./canny --input data --output results/edges_sweep \
  --csv results/timings_sweep.csv --hysteresis sweep 2>&1 |
  tee results/run_sweep.log

python3 scripts/summarize.py
python3 scripts/convert_images.py to-png results/edges results/png
python3 scripts/convert_images.py to-png data results/png_inputs
rm -rf results/edges results/edges_sweep  # PNG copies are enough.

zip -qr results.zip results
echo "Done. Download results.zip and commit the results/ folder."
