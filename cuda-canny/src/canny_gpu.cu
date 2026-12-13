// Copyright 2026 CUDA Canny capstone project.
// CUDA kernels and host driver for the Canny edge detector.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/canny.h"

namespace canny {
namespace {

constexpr int kBlockX = 32;
constexpr int kBlockY = 8;
constexpr int kTile = 16;              // Tiled hysteresis: pixels per side.
constexpr int kPadded = kTile + 2;     // Tile plus a one-pixel halo.

void Check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(status));
  }
}

// ---------------------------------------------------------------- Kernels

__global__ void GrayKernel(const uint8_t* src, uint8_t* dst, int width,
                           int height, int channels) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  const uint8_t* p = src + static_cast<size_t>(i) * channels;
  dst[i] = channels == 3 ? Luma(p[0], p[1], p[2]) : p[0];
}

__global__ void BlurRowKernel(const uint8_t* src, uint16_t* dst, int width,
                              int height, GaussianKernel kernel) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * width + x] = BlurRow(src, x, y, width, kernel);
}

__global__ void BlurColumnKernel(const uint16_t* src, uint8_t* dst, int width,
                                 int height, GaussianKernel kernel) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  dst[y * width + x] = BlurColumn(src, x, y, width, height, kernel);
}

__global__ void SobelKernel(const uint8_t* src, uint16_t* magnitude,
                            uint8_t* direction, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  Sobel(src, x, y, width, height, &magnitude[i], &direction[i]);
}

__global__ void SuppressKernel(const uint16_t* magnitude,
                               const uint8_t* direction, uint8_t* labels,
                               int width, int height, int low, int high) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  labels[y * width + x] = SuppressAndClassify(magnitude, direction, x, y,
                                              width, height, low, high);
}

// Baseline hysteresis: each launch grows strong edges by about one pixel.
// Labels only ever change from weak to strong, so the unsynchronized reads of
// neighbors can delay a promotion by a pass but cannot change the result.
__global__ void SweepKernel(uint8_t* labels, int width, int height,
                            int* changed) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height || labels[y * width + x] != kWeak) return;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int nx = x + dx;
      const int ny = y + dy;
      if (nx >= 0 && nx < width && ny >= 0 && ny < height &&
          labels[ny * width + nx] == kStrong) {
        labels[y * width + x] = kStrong;
        *changed = 1;
        return;
      }
    }
  }
}

// Tiled hysteresis: each thread block copies a tile into shared memory and
// iterates there until nothing changes, so an edge can cross a whole tile in
// one launch instead of advancing a single pixel.
__global__ void TiledKernel(uint8_t* labels, int width, int height,
                            int* changed) {
  __shared__ uint8_t tile[kPadded][kPadded];
  const int left = blockIdx.x * kTile - 1;
  const int top = blockIdx.y * kTile - 1;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  // 256 threads load 324 cells, so each thread strides over the padded tile.
  for (int c = ty * kTile + tx; c < kPadded * kPadded; c += kTile * kTile) {
    const int x = left + c % kPadded;
    const int y = top + c / kPadded;
    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
    tile[c / kPadded][c % kPadded] = inside ? labels[y * width + x] : kNone;
  }
  __syncthreads();

  bool promoted = false;
  bool again = true;
  while (again) {
    bool local = false;
    if (tile[ty + 1][tx + 1] == kWeak) {
      for (int dy = 0; dy <= 2 && !local; ++dy) {
        for (int dx = 0; dx <= 2; ++dx) {
          if (tile[ty + dy][tx + dx] == kStrong) {
            local = true;
            break;
          }
        }
      }
      if (local) {
        tile[ty + 1][tx + 1] = kStrong;
        promoted = true;
      }
    }
    // Block-wide OR, which is also a barrier.
    again = __syncthreads_or(local) != 0;
  }

  if (promoted) {
    labels[(top + 1 + ty) * width + left + 1 + tx] = kStrong;
    *changed = 1;
  }
}

__global__ void FinalizeKernel(uint8_t* labels, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) labels[i] = labels[i] == kStrong ? 255 : 0;
}

// ---------------------------------------------------------------- Helpers

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { cudaFree(data_); }

  void Reserve(size_t count) {
    if (count <= capacity_) return;
    cudaFree(data_);
    data_ = nullptr;
    capacity_ = 0;
    Check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    capacity_ = count;
  }
  T* get() const { return data_; }

 private:
  T* data_ = nullptr;
  size_t capacity_ = 0;
};

// Times one pipeline stage, waiting for the GPU so the number is meaningful.
template <typename Function>
double Timed(cudaEvent_t start, cudaEvent_t stop, Function&& stage) {
  Check(cudaEventRecord(start), "cudaEventRecord");
  stage();
  Check(cudaEventRecord(stop), "cudaEventRecord");
  Check(cudaEventSynchronize(stop), "GPU stage failed");
  float milliseconds = 0;
  Check(cudaEventElapsedTime(&milliseconds, start, stop), "elapsed time");
  return milliseconds;
}

}  // namespace

struct GpuDetector::Buffers {
  DeviceBuffer<uint8_t> input, gray, blurred, direction, labels;
  DeviceBuffer<uint16_t> rows, magnitude;
  DeviceBuffer<int> changed;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

GpuDetector::GpuDetector() : buffers_(new Buffers) {
  Check(cudaEventCreate(&buffers_->start), "cudaEventCreate");
  Check(cudaEventCreate(&buffers_->stop), "cudaEventCreate");
  buffers_->changed.Reserve(1);
}

GpuDetector::~GpuDetector() {
  cudaEventDestroy(buffers_->start);
  cudaEventDestroy(buffers_->stop);
}

std::string GpuDetector::DeviceName() {
  cudaDeviceProp properties;
  Check(cudaGetDeviceProperties(&properties, 0), "no CUDA device");
  return properties.name;
}

std::vector<uint8_t> GpuDetector::Detect(const Image& image,
                                         const Params& params,
                                         Timings* timings) {
  Buffers& b = *buffers_;
  const int width = image.width;
  const int height = image.height;
  const int size = width * height;
  b.input.Reserve(image.pixels.size());
  b.gray.Reserve(size);
  b.rows.Reserve(size);
  b.blurred.Reserve(size);
  b.magnitude.Reserve(size);
  b.direction.Reserve(size);
  b.labels.Reserve(size);

  const GaussianKernel kernel = MakeGaussian(params.sigma);
  const dim3 block(kBlockX, kBlockY);
  const dim3 grid((width + kBlockX - 1) / kBlockX,
                  (height + kBlockY - 1) / kBlockY);
  std::vector<uint8_t> edges(size);
  *timings = Timings();

  timings->upload = Timed(b.start, b.stop, [&] {
    Check(cudaMemcpy(b.input.get(), image.pixels.data(), image.pixels.size(),
                     cudaMemcpyHostToDevice),
          "upload");
  });
  timings->gray = Timed(b.start, b.stop, [&] {
    GrayKernel<<<grid, block>>>(b.input.get(), b.gray.get(), width, height,
                                image.channels);
  });
  timings->blur = Timed(b.start, b.stop, [&] {
    BlurRowKernel<<<grid, block>>>(b.gray.get(), b.rows.get(), width, height,
                                   kernel);
    BlurColumnKernel<<<grid, block>>>(b.rows.get(), b.blurred.get(), width,
                                      height, kernel);
  });
  timings->sobel = Timed(b.start, b.stop, [&] {
    SobelKernel<<<grid, block>>>(b.blurred.get(), b.magnitude.get(),
                                 b.direction.get(), width, height);
  });
  timings->suppress = Timed(b.start, b.stop, [&] {
    SuppressKernel<<<grid, block>>>(b.magnitude.get(), b.direction.get(),
                                    b.labels.get(), width, height, params.low,
                                    params.high);
  });
  timings->hysteresis = Timed(b.start, b.stop, [&] {
    const dim3 tile_block(kTile, kTile);
    const dim3 tile_grid((width + kTile - 1) / kTile,
                         (height + kTile - 1) / kTile);
    int changed = 1;
    while (changed != 0) {
      Check(cudaMemset(b.changed.get(), 0, sizeof(int)), "cudaMemset");
      if (params.hysteresis == Hysteresis::kTiled) {
        TiledKernel<<<tile_grid, tile_block>>>(b.labels.get(), width, height,
                                               b.changed.get());
      } else {
        SweepKernel<<<grid, block>>>(b.labels.get(), width, height,
                                     b.changed.get());
      }
      Check(cudaMemcpy(&changed, b.changed.get(), sizeof(int),
                       cudaMemcpyDeviceToHost),
            "hysteresis flag");
      ++timings->hysteresis_passes;
    }
    FinalizeKernel<<<(size + 255) / 256, 256>>>(b.labels.get(), size);
  });
  timings->download = Timed(b.start, b.stop, [&] {
    Check(cudaMemcpy(edges.data(), b.labels.get(), size,
                     cudaMemcpyDeviceToHost),
          "download");
  });
  return edges;
}

}  // namespace canny
