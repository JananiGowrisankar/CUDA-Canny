# Batch Canny Edge Detection in CUDA

A Canny edge detector written from scratch in CUDA C++. It processes a whole
folder of images in one run, times every pipeline stage, and checks each GPU
result pixel by pixel against a CPU implementation.

## Pipeline

| Stage | Kernel | Technique |
|---|---|---|
| Grayscale | `GrayKernel` | per-pixel map |
| Gaussian blur | `BlurRowKernel`, `BlurColumnKernel` | separable convolution |
| Gradient | `SobelKernel` | 3x3 stencil |
| Thinning and thresholds | `SuppressKernel` | non-maximum suppression |
| Edge tracking | `TiledKernel` or `SweepKernel` | iterative flood fill |
| Output | `FinalizeKernel` | per-pixel map |

No OpenCV, NPP or other image library is used.

**Hysteresis** is the hard part, because whether a weak pixel is an edge can
depend on a strong pixel far away.

- `sweep`: every launch checks each weak pixel's 8 neighbors, so an edge grows
  by roughly one pixel per launch.
- `tiled`: each 16x16 thread block copies its tile into `__shared__` memory and
  iterates until the tile is stable, using `__syncthreads_or`. Edges cross a
  whole tile per launch, which means far fewer launches and global reads.

**Verification:** all math is integer (fixed-point Gaussian, L1 gradient,
integer direction test) and is shared by CPU and GPU in `src/canny_core.h`.
The two outputs must therefore be identical, not just similar.

## Requirements

- NVIDIA GPU, CUDA toolkit (`nvcc`), `g++` with C++17, `make`, `zip`
- Python 3 with `numpy` and `Pillow` (test images and format conversion)

Google Colab with a T4 GPU has all of these preinstalled.

## Run on Google Colab

1. Runtime -> Change runtime type -> **T4 GPU**.
2. In a cell (use your repository URL):

```
!git clone https://github.com/YOUR_USERNAME/cuda-canny.git
%cd cuda-canny
!bash run.sh
```

3. Download the results:

```python
from google.colab import files
files.download('results.zip')
```

## Run locally (Linux)

```
pip install numpy pillow
bash run.sh
```

## Command line

```
make
./canny --input data --output results/edges --hysteresis tiled --sigma 1.4
```

| Option | Meaning | Default |
|---|---|---|
| `--input DIR` | folder of `.pgm` / `.ppm` images | `data` |
| `--output DIR` | folder for edge maps | `results/edges` |
| `--csv FILE` | per-stage timing log | `results/timings.csv` |
| `--mode M` | `gpu`, `cpu` or `both` | `both` |
| `--hysteresis H` | `tiled` or `sweep` | `tiled` |
| `--sigma S` | Gaussian sigma, 0.3 to 3.5 | `1.4` |
| `--low N`, `--high N` | gradient thresholds | `40`, `100` |
| `--repeat N` | timed runs per image, median reported | `5` |

Exit code 0 means success, 2 means GPU and CPU outputs differed, 1 means error.

To use your own photos, put JPG/PNG/TIFF files (for example from the
[USC SIPI database](https://sipi.usc.edu/database/database.php)) in `photos/`
before running `run.sh`.

## Proof of execution (`results/`, created by `run.sh`)

| File | Content |
|---|---|
| `environment.log` | `nvidia-smi` and `nvcc` versions |
| `build.log`, `run_tiled.log`, `run_sweep.log` | console output |
| `timings_tiled.csv`, `timings_sweep.csv` | per-image, per-stage times |
| `summary.md` | comparison table |
| `png_inputs/`, `png/` | input images and their edge maps |

## Timing method

GPU stages are timed with CUDA events and include host-device transfers. Each
number is the median of `--repeat` runs, after one warm-up. The CPU baseline is
single-threaded (`-O3`), so speedups are relative to one core. File input and
output are not timed.

## Layout

```
src/        canny_core.h (shared math), canny_gpu.cu, canny_cpu.cc,
            image_io.cc, main.cc
scripts/    test image generator, format converter, summary table
docs/       project description and presentation script
Makefile    run.sh
```

## Code style

Follows the Google C++ Style Guide; check with `make lint` (needs `cpplint`).
