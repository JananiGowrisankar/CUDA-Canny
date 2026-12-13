// Copyright 2026 CUDA Canny capstone project.
// Command line front end: runs edge detection over a directory of images,
// compares GPU output with the CPU reference, and logs timings to CSV.

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/canny.h"
#include "src/image_io.h"

namespace {

struct Options {
  std::string input = "data";
  std::string output = "results/edges";
  std::string csv = "results/timings.csv";
  std::string mode = "both";
  int repeat = 5;
  canny::Params params;
};

// NOLINTBEGIN: aligned help text, one string literal per output line.
constexpr char kUsage[] =
    "Usage: canny [options]\n"
    "  --input DIR        folder of .pgm/.ppm images      (data)\n"
    "  --output DIR       folder for edge maps            (results/edges)\n"
    "  --csv FILE         timing log                      (results/timings.csv)\n"
    "  --mode M           gpu | cpu | both                (both)\n"
    "  --hysteresis H     tiled | sweep                   (tiled)\n"
    "  --sigma S          Gaussian sigma, 0.3 to 3.5      (1.4)\n"
    "  --low N            low gradient threshold          (40)\n"
    "  --high N           high gradient threshold         (100)\n"
    "  --repeat N         timed runs per image, median    (5)\n"
    "  --help             show this text\n";
// NOLINTEND

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help") {
      std::fputs(kUsage, stdout);
      std::exit(0);
    }
    if (i + 1 >= argc) throw std::invalid_argument("missing value: " + flag);
    const std::string value = argv[++i];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--csv") {
      options.csv = value;
    } else if (flag == "--mode") {
      if (value != "gpu" && value != "cpu" && value != "both") {
        throw std::invalid_argument("--mode must be gpu, cpu or both");
      }
      options.mode = value;
    } else if (flag == "--hysteresis") {
      if (value != "tiled" && value != "sweep") {
        throw std::invalid_argument("--hysteresis must be tiled or sweep");
      }
      options.params.hysteresis = value == "tiled" ? canny::Hysteresis::kTiled
                                                   : canny::Hysteresis::kSweep;
    } else if (flag == "--sigma") {
      options.params.sigma = std::stof(value);
    } else if (flag == "--low") {
      options.params.low = std::stoi(value);
    } else if (flag == "--high") {
      options.params.high = std::stoi(value);
    } else if (flag == "--repeat") {
      options.repeat = std::stoi(value);
    } else {
      throw std::invalid_argument("unknown option: " + flag);
    }
  }
  const canny::Params& p = options.params;
  if (p.sigma < 0.3f || p.sigma > 3.5f || p.low < 0 || p.high < p.low ||
      options.repeat < 1) {
    throw std::invalid_argument(
        "need 0.3 <= sigma <= 3.5, 0 <= low <= high, repeat >= 1");
  }
  return options;
}

std::vector<std::filesystem::path> ListImages(const std::string& directory) {
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(directory)) {
    const std::string extension = entry.path().extension().string();
    if (extension == ".pgm" || extension == ".ppm") {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) {
    throw std::runtime_error("no .pgm or .ppm files in " + directory);
  }
  return paths;
}

// Returns the run with the median total time.
canny::Timings Median(std::vector<canny::Timings> runs) {
  std::sort(runs.begin(), runs.end(),
            [](const canny::Timings& a, const canny::Timings& b) {
              return a.Total() < b.Total();
            });
  return runs[runs.size() / 2];
}

void WriteRow(std::ofstream* csv, const std::string& name,
              const canny::Image& image, const std::string& backend,
              const canny::Timings& t, int64_t mismatches) {
  *csv << name << ',' << image.width << ',' << image.height << ',' << backend
       << ',' << t.upload << ',' << t.gray << ',' << t.blur << ',' << t.sobel
       << ',' << t.suppress << ',' << t.hysteresis << ',' << t.download << ','
       << t.Total() << ',' << t.hysteresis_passes << ',';
  if (mismatches >= 0) *csv << mismatches;
  *csv << '\n';
}

int Run(const Options& options) {
  const bool use_cpu = options.mode != "gpu";
  const bool use_gpu = options.mode != "cpu";
  const std::vector<std::filesystem::path> paths = ListImages(options.input);
  std::filesystem::create_directories(options.output);
  const std::filesystem::path csv_parent =
      std::filesystem::path(options.csv).parent_path();
  if (!csv_parent.empty()) std::filesystem::create_directories(csv_parent);
  std::ofstream csv(options.csv);
  if (!csv) throw std::runtime_error("cannot write " + options.csv);
  csv << "image,width,height,backend,upload_ms,gray_ms,blur_ms,sobel_ms,"
         "suppress_ms,hysteresis_ms,download_ms,total_ms,hysteresis_passes,"
         "mismatched_pixels\n";

  std::unique_ptr<canny::GpuDetector> gpu;
  const std::string gpu_name =
      options.params.hysteresis == canny::Hysteresis::kTiled ? "gpu_tiled"
                                                             : "gpu_sweep";
  if (use_gpu) {
    std::printf("GPU: %s\n", canny::GpuDetector::DeviceName().c_str());
    gpu = std::make_unique<canny::GpuDetector>();
    // Warm up so driver initialization is not charged to the first image.
    canny::Timings ignored;
    gpu->Detect(canny::ReadPnm(paths.front().string()), options.params,
                &ignored);
  }

  int64_t total_mismatches = 0;
  for (const std::filesystem::path& path : paths) {
    const canny::Image image = canny::ReadPnm(path.string());
    const std::string name = path.filename().string();
    std::vector<uint8_t> cpu_edges, gpu_edges;
    canny::Timings cpu_time, gpu_time;
    if (use_cpu) {
      std::vector<canny::Timings> runs(options.repeat);
      for (auto& t : runs) {
        cpu_edges = canny::DetectCpu(image, options.params, &t);
      }
      cpu_time = Median(runs);
      WriteRow(&csv, name, image, "cpu", cpu_time, -1);
    }
    int64_t mismatches = -1;
    if (use_gpu) {
      std::vector<canny::Timings> runs(options.repeat);
      for (auto& t : runs) {
        gpu_edges = gpu->Detect(image, options.params, &t);
      }
      gpu_time = Median(runs);
      if (use_cpu) {
        mismatches = 0;
        for (size_t i = 0; i < gpu_edges.size(); ++i) {
          mismatches += gpu_edges[i] != cpu_edges[i];
        }
        total_mismatches += mismatches;
      }
      WriteRow(&csv, name, image, gpu_name, gpu_time, mismatches);
    }

    const std::filesystem::path out_name = path.stem().string() + "_edges.pgm";
    const std::string out =
        (std::filesystem::path(options.output) / out_name).string();
    canny::WritePgm(out, image.width, image.height,
                    use_gpu ? gpu_edges : cpu_edges);

    std::printf("%-28s %5dx%-5d", name.c_str(), image.width, image.height);
    if (use_cpu) std::printf(" cpu %9.2f ms", cpu_time.Total());
    if (use_gpu) {
      std::printf(" %s %8.2f ms (%d passes)", gpu_name.c_str(),
                  gpu_time.Total(), gpu_time.hysteresis_passes);
    }
    if (mismatches >= 0) {
      std::printf(" speedup %6.1fx mismatches %" PRId64,
                  cpu_time.Total() / gpu_time.Total(), mismatches);
    }
    std::printf("\n");
  }
  std::printf("Processed %zu images. Edge maps: %s  Timings: %s\n",
              paths.size(), options.output.c_str(), options.csv.c_str());
  if (use_cpu && use_gpu) {
    std::printf("Verification: %s\n",
                total_mismatches == 0 ? "PASS (GPU matches CPU exactly)"
                                      : "FAIL");
  }
  return total_mismatches == 0 ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(ParseOptions(argc, argv));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Error: %s\n%s", error.what(), kUsage);
    return 1;
  }
}
