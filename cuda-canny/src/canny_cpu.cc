// Copyright 2026 CUDA Canny capstone project.
// Single-threaded CPU reference for the Canny edge detector.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#include "src/canny.h"

namespace canny {
namespace {

// Returns milliseconds since *start and restarts the stopwatch.
double Lap(std::chrono::steady_clock::time_point* start) {
  const auto now = std::chrono::steady_clock::now();
  const std::chrono::duration<double, std::milli> elapsed = now - *start;
  *start = now;
  return elapsed.count();
}

// Depth-first flood fill from every strong pixel into connected weak pixels.
void TrackEdges(int width, int height, std::vector<uint8_t>* labels) {
  std::vector<int> stack;
  const int size = width * height;
  for (int i = 0; i < size; ++i) {
    if ((*labels)[i] == kStrong) stack.push_back(i);
  }
  while (!stack.empty()) {
    const int index = stack.back();
    stack.pop_back();
    const int x = index % width;
    const int y = index / width;
    for (int ny = std::max(y - 1, 0); ny <= std::min(y + 1, height - 1); ++ny) {
      for (int nx = std::max(x - 1, 0); nx <= std::min(x + 1, width - 1);
           ++nx) {
        const int neighbor = ny * width + nx;
        if ((*labels)[neighbor] == kWeak) {
          (*labels)[neighbor] = kStrong;
          stack.push_back(neighbor);
        }
      }
    }
  }
}

}  // namespace

GaussianKernel MakeGaussian(float sigma) {
  GaussianKernel kernel = {};
  kernel.radius =
      Clamp(static_cast<int>(std::ceil(2.0f * sigma)), 1, kMaxRadius);
  double raw[2 * kMaxRadius + 1];
  double total = 0;
  for (int i = -kernel.radius; i <= kernel.radius; ++i) {
    raw[i + kernel.radius] = std::exp(-(i * i) / (2.0 * sigma * sigma));
    total += raw[i + kernel.radius];
  }
  int sum = 0;
  for (int i = 0; i <= 2 * kernel.radius; ++i) {
    kernel.weights[i] =
        static_cast<int>(std::lround(raw[i] * kWeightSum / total));
    sum += kernel.weights[i];
  }
  // Put the rounding error in the center so the weights sum to exactly 256.
  kernel.weights[kernel.radius] += kWeightSum - sum;
  return kernel;
}

std::vector<uint8_t> DetectCpu(const Image& image, const Params& params,
                               Timings* timings) {
  const int width = image.width;
  const int height = image.height;
  const int size = width * height;
  const GaussianKernel kernel = MakeGaussian(params.sigma);
  std::vector<uint8_t> gray(size), blurred(size), direction(size), labels(size);
  std::vector<uint16_t> rows(size), magnitude(size);
  *timings = Timings();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < size; ++i) {
    const uint8_t* p = &image.pixels[i * image.channels];
    gray[i] = image.channels == 3 ? Luma(p[0], p[1], p[2]) : p[0];
  }
  timings->gray = Lap(&start);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      rows[y * width + x] = BlurRow(gray.data(), x, y, width, kernel);
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      blurred[y * width + x] =
          BlurColumn(rows.data(), x, y, width, height, kernel);
    }
  }
  timings->blur = Lap(&start);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int i = y * width + x;
      Sobel(blurred.data(), x, y, width, height, &magnitude[i], &direction[i]);
    }
  }
  timings->sobel = Lap(&start);

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      labels[y * width + x] =
          SuppressAndClassify(magnitude.data(), direction.data(), x, y, width,
                              height, params.low, params.high);
    }
  }
  timings->suppress = Lap(&start);

  TrackEdges(width, height, &labels);
  for (uint8_t& label : labels) label = label == kStrong ? 255 : 0;
  timings->hysteresis = Lap(&start);
  timings->hysteresis_passes = 1;
  return labels;
}

}  // namespace canny
