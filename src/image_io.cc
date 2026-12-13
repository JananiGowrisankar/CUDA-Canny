// Copyright 2026 CUDA Canny capstone project.
// Minimal PGM/PPM input and output, so the program needs no image library.

#include "src/image_io.h"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace canny {
namespace {

constexpr int kMaxSide = 16384;

// Reads the next header number, skipping whitespace and '#' comments.
int ReadHeaderValue(std::istream* in) {
  int c = in->peek();
  while (c == '#' || std::isspace(c)) {
    if (c == '#') {
      std::string comment;
      std::getline(*in, comment);
    } else {
      in->get();
    }
    c = in->peek();
  }
  int value = 0;
  if (!(*in >> value)) throw std::runtime_error("bad PNM header");
  return value;
}

}  // namespace

Image ReadPnm(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string magic;
  in >> magic;
  if (magic != "P5" && magic != "P6") {
    throw std::runtime_error(path + " is not a binary PGM or PPM file");
  }
  Image image;
  image.channels = magic == "P6" ? 3 : 1;
  image.width = ReadHeaderValue(&in);
  image.height = ReadHeaderValue(&in);
  const int max_value = ReadHeaderValue(&in);
  if (image.width <= 0 || image.width > kMaxSide || image.height <= 0 ||
      image.height > kMaxSide || max_value != 255) {
    throw std::runtime_error(path + ": unsupported size or bit depth");
  }
  in.get();  // Exactly one whitespace byte separates header and pixels.
  image.pixels.resize(static_cast<size_t>(image.width) * image.height *
                      image.channels);
  in.read(reinterpret_cast<char*>(image.pixels.data()), image.pixels.size());
  if (static_cast<size_t>(in.gcount()) != image.pixels.size()) {
    throw std::runtime_error(path + " is truncated");
  }
  return image;
}

void WritePgm(const std::string& path, int width, int height,
              const std::vector<uint8_t>& pixels) {
  std::ofstream out(path, std::ios::binary);
  out << "P5\n" << width << ' ' << height << "\n255\n";
  out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
  if (!out) throw std::runtime_error("cannot write " + path);
}

}  // namespace canny
