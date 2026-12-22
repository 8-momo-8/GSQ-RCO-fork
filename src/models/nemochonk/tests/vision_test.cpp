#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "src/models/nemochonk/runtime/source_index.hpp"
#include "src/models/nemochonk/vision/encoder.hpp"
#include "src/models/nemochonk/vision/image.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: nemochonk_vision_test <model-dir> <image> <out.f32>\n";
    return 2;
  }
  using namespace gufo::models::nemochonk;
  std::string error;
  SourceIndex source;
  if (!LoadSourceIndex(argv[1], &source, &error)) {
    std::cerr << "index failed: " << error << "\n";
    return 1;
  }
  auto encoder = native_vision::VisionEncoder::Load(source, &error);
  if (!encoder) {
    std::cerr << "vision load failed: " << error << "\n";
    return 1;
  }
  std::ifstream input(argv[2], std::ios::binary);
  std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),
                                  std::istreambuf_iterator<char>());
  auto prepared = native_vision::DecodeAndPrepareImage(bytes);
  std::cout << "prepared " << prepared.width << "x" << prepared.height
            << " grid=" << prepared.grid_w << "x" << prepared.grid_h
            << " tok=" << prepared.tok_w << "x" << prepared.tok_h
            << " chunk_tokens=" << prepared.ImageChunkTokens() << "\n";
  std::vector<float> rows;
  const auto t0 = std::chrono::steady_clock::now();
  if (!encoder->Encode(prepared, &rows, &error)) {
    std::cerr << "encode failed: " << error << "\n";
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::cout << "encoded " << rows.size() / 3072 << " rows in " << ms
            << " ms, first=" << rows[0] << "\n";
  FILE* out = std::fopen(argv[3], "wb");
  if (out == nullptr)
    return 1;
  std::fwrite(rows.data(), sizeof(float), rows.size(), out);
  std::fclose(out);
  return 0;
}
