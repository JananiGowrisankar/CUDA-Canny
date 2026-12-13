// Copyright 2026 CUDA Canny capstone project.
// Public interface of the CPU and CUDA Canny edge detectors.

#ifndef SRC_CANNY_H_
#define SRC_CANNY_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/canny_core.h"

namespace canny {

enum class Hysteresis { kSweep, kTiled };

struct Params {
  float sigma = 1.4f;
  int low = 40;
  int high = 100;
  Hysteresis hysteresis = Hysteresis::kTiled;
};

// Stage times in milliseconds for one image.
struct Timings {
  double upload = 0;
  double gray = 0;
  double blur = 0;
  double sobel = 0;
  double suppress = 0;
  double hysteresis = 0;
  double download = 0;
  int hysteresis_passes = 0;

  double Total() const {
    return upload + gray + blur + sobel + suppress + hysteresis + download;
  }
};

// 8-bit image, row-major, with 1 (gray) or 3 (RGB) interleaved channels.
struct Image {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<uint8_t> pixels;
};

GaussianKernel MakeGaussian(float sigma);

// Single-threaded reference implementation. Edges are 255, background 0.
std::vector<uint8_t> DetectCpu(const Image& image, const Params& params,
                               Timings* timings);

// CUDA implementation. Device buffers are reused between images and only grow.
class GpuDetector {
 public:
  GpuDetector();
  ~GpuDetector();
  GpuDetector(const GpuDetector&) = delete;
  GpuDetector& operator=(const GpuDetector&) = delete;

  std::vector<uint8_t> Detect(const Image& image, const Params& params,
                              Timings* timings);
  static std::string DeviceName();

 private:
  struct Buffers;
  std::unique_ptr<Buffers> buffers_;
};

}  // namespace canny

#endif  // SRC_CANNY_H_
