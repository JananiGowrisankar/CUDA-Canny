// Copyright 2026 CUDA Canny capstone project.
// Per-pixel Canny math shared by the CPU reference and the CUDA kernels.
//
// Everything here is integer arithmetic, so the CPU and GPU outputs must match
// bit for bit. That turns the CPU version into an exact test of the GPU one.

#ifndef SRC_CANNY_CORE_H_
#define SRC_CANNY_CORE_H_

#include <cstdint>

#ifdef __CUDACC__
#define CANNY_HD __host__ __device__
#else
#define CANNY_HD
#endif

namespace canny {

constexpr int kMaxRadius = 7;
constexpr int kWeightSum = 256;  // Gaussian weights are 8-bit fixed point.
constexpr uint8_t kNone = 0;
constexpr uint8_t kWeak = 1;
constexpr uint8_t kStrong = 2;

struct GaussianKernel {
  int radius;
  int weights[2 * kMaxRadius + 1];
};

CANNY_HD inline int Clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// ITU-R BT.601 luma in fixed point.
CANNY_HD inline uint8_t Luma(int r, int g, int b) {
  return static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
}

// Horizontal Gaussian pass. The result is scaled by 256 and fits in 16 bits.
CANNY_HD inline uint16_t BlurRow(const uint8_t* src, int x, int y, int width,
                                 const GaussianKernel& k) {
  int sum = 0;
  for (int i = -k.radius; i <= k.radius; ++i) {
    const int column = Clamp(x + i, 0, width - 1);
    sum += k.weights[i + k.radius] * src[y * width + column];
  }
  return static_cast<uint16_t>(sum);
}

// Vertical Gaussian pass, rounding back to 8 bits.
CANNY_HD inline uint8_t BlurColumn(const uint16_t* src, int x, int y,
                                   int width, int height,
                                   const GaussianKernel& k) {
  int sum = 0;
  for (int i = -k.radius; i <= k.radius; ++i) {
    const int row = Clamp(y + i, 0, height - 1);
    sum += k.weights[i + k.radius] * src[row * width + x];
  }
  return static_cast<uint8_t>((sum + (1 << 15)) >> 16);
}

// 3x3 Sobel. Writes the L1 gradient magnitude and the direction sector:
// 0 = horizontal gradient, 1 = 45 degrees, 2 = vertical, 3 = 135 degrees.
CANNY_HD inline void Sobel(const uint8_t* src, int x, int y, int width,
                           int height, uint16_t* magnitude,
                           uint8_t* direction) {
  const int xm = Clamp(x - 1, 0, width - 1);
  const int xp = Clamp(x + 1, 0, width - 1);
  const int ym = Clamp(y - 1, 0, height - 1) * width;
  const int yc = y * width;
  const int yp = Clamp(y + 1, 0, height - 1) * width;
  const int gx = src[ym + xp] + 2 * src[yc + xp] + src[yp + xp] -
                 src[ym + xm] - 2 * src[yc + xm] - src[yp + xm];
  const int gy = src[yp + xm] + 2 * src[yp + x] + src[yp + xp] -
                 src[ym + xm] - 2 * src[ym + x] - src[ym + xp];
  const int ax = gx < 0 ? -gx : gx;
  const int ay = gy < 0 ? -gy : gy;
  *magnitude = static_cast<uint16_t>(ax + ay);
  // tan(22.5 deg) * 2^15 = 13573, so no floating point or atan2 is needed.
  const int tan22 = ax * 13573;
  const int tan67 = tan22 + (ax << 16);
  const int scaled_ay = ay << 15;
  if (scaled_ay <= tan22) {
    *direction = 0;
  } else if (scaled_ay > tan67) {
    *direction = 2;
  } else {
    *direction = ((gx ^ gy) >= 0) ? 1 : 3;
  }
}

// Non-maximum suppression followed by the double threshold.
CANNY_HD inline uint8_t SuppressAndClassify(const uint16_t* mag,
                                            const uint8_t* dir, int x, int y,
                                            int width, int height, int low,
                                            int high) {
  const int index = y * width + x;
  const int m = mag[index];
  if (m <= low) return kNone;
  int dx = 1;
  int dy = 0;
  if (dir[index] == 1) {
    dy = 1;
  } else if (dir[index] == 2) {
    dx = 0;
    dy = 1;
  } else if (dir[index] == 3) {
    dx = -1;
    dy = 1;
  }
  const int ax = x - dx;
  const int ay = y - dy;
  const int bx = x + dx;
  const int by = y + dy;
  const int before = (ax >= 0 && ax < width && ay >= 0 && ay < height)
                         ? mag[ay * width + ax]
                         : 0;
  const int after = (bx >= 0 && bx < width && by >= 0 && by < height)
                        ? mag[by * width + bx]
                        : 0;
  // ">" on one side and ">=" on the other keeps flat ridges one pixel wide.
  if (m <= before || m < after) return kNone;
  return m > high ? kStrong : kWeak;
}

}  // namespace canny

#endif  // SRC_CANNY_CORE_H_
