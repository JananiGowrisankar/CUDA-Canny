# Project description

**Title:** Batch Canny edge detection in CUDA, verified against the CPU

**Goal:** Edge detection is a building block of computer vision (documents,
robotics, medical images). I wanted to build a complete multi-kernel GPU
pipeline myself, not call a library, and prove that it is correct.

**What it does:** Reads a folder of images and runs grayscale conversion,
separable Gaussian blur, Sobel gradients, non-maximum suppression, double
thresholding and hysteresis on the GPU. It writes edge maps and per-stage
timings, and compares every output pixel with a CPU implementation.

**Challenges:**

1. *Hysteresis is not naturally parallel.* The simple GPU version relaunches a
   kernel until nothing changes, which needs many passes for long edges. The
   improved version iterates inside 16x16 tiles in shared memory with
   `__syncthreads_or`. A spiral test image exercises the worst case.
2. *Comparing CPU and GPU fairly.* Floating-point results can differ slightly
   between the two, so the whole pipeline uses integer arithmetic and the
   outputs must match exactly.
3. *Honest timing.* Times include transfers, use a warm-up run and report the
   median of several runs.

**Results:** <!-- Paste the table from results/summary.md here. -->

**Lessons learned:** <!-- 2 or 3 sentences in your own words, after the run. -->

**Next steps:** process video frames as a stream, overlap transfers with
computation using CUDA streams, and replace tile sweeps with a GPU union-find.
