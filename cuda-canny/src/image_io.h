// Copyright 2026 CUDA Canny capstone project.
// Minimal reader and writer for binary PGM (P5) and PPM (P6) images.

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

#include "src/canny.h"

namespace canny {

// Throws std::runtime_error if the file is missing or not 8-bit P5/P6.
Image ReadPnm(const std::string& path);

void WritePgm(const std::string& path, int width, int height,
              const std::vector<uint8_t>& pixels);

}  // namespace canny

#endif  // SRC_IMAGE_IO_H_
