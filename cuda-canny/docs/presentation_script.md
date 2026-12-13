# Presentation script (about 7 minutes)

Record your screen with your voice. Say it in your own words.

## 1. Goal (0:00-0:45)
Show: README title and one input image next to its edge map.
- "I built a Canny edge detector in CUDA that processes a folder of images."
- Why you care about it (your own reason).

## 2. The algorithm (0:45-2:00)
Show: the pipeline table in the README.
- Gray, blur, gradient, thinning, thresholds, edge tracking.
- Which stages are independent per pixel, and why the last one is not.

## 3. Code walkthrough (2:00-4:00)
Show: `src/canny_gpu.cu`.
- `BlurRowKernel` / `BlurColumnKernel`: separable filter costs 2n, not n*n.
- `SweepKernel`: simple, one pixel of growth per launch.
- `TiledKernel`: shared memory, halo, `__syncthreads_or`.
- Why the race between neighbors is harmless: labels only go weak -> strong.
- `canny_core.h`: the same integer math runs on CPU and GPU.

## 4. Live demo (4:00-5:30)
Show: Colab with the T4.
- `!nvidia-smi`, then `!bash run.sh` (start it early, or cut the wait).
- Point out "Verification: PASS" and the pass counts.
- Try `!./canny --input data --sigma 3 --low 20 --high 60` and show the change.

## 5. Results (5:30-6:30)
Show: `results/summary.md` and two or three edge maps.
- Where is the speedup largest? What happens for small images, and why?
- Tiled against sweep: compare both time and passes, especially the spiral.
- Which stage dominates? Look in `timings_tiled.csv`.

## 6. Challenges and next steps (6:30-7:00)
- Hysteresis, exact verification, fair timing.
- Video streaming, CUDA streams, union-find hysteresis.
