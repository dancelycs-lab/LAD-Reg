#include "pointmatcher/PointMatcher.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using PM = PointMatcher<float>;
using DP = PM::DataPoints;

DP load_xyz64(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const auto bytes = in.tellg();
  if (bytes <= 0 || static_cast<long long>(bytes) % (3 * sizeof(double)) != 0)
    throw std::runtime_error("invalid xyz64 file " + path);
  in.seekg(0);
  const std::size_t count = static_cast<std::size_t>(bytes) / (3 * sizeof(double));
  std::vector<double> raw(3 * count);
  in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
  PM::Matrix features(4, count);
  for (std::size_t i = 0; i < count; ++i) {
    features(0, i) = static_cast<float>(raw[3 * i]);
    features(1, i) = static_cast<float>(raw[3 * i + 1]);
    features(2, i) = static_cast<float>(raw[3 * i + 2]);
    features(3, i) = 1.0f;
  }
  DP::Labels labels;
  labels.push_back(DP::Label("x", 1));
  labels.push_back(DP::Label("y", 1));
  labels.push_back(DP::Label("z", 1));
  labels.push_back(DP::Label("pad", 1));
  return DP(features, labels);
}

PM::TransformationParameters load_matrix(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  PM::TransformationParameters T(4, 4);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      if (!(in >> T(r, c))) throw std::runtime_error("invalid matrix " + path);
  return T;
}

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: pair_register source.xyz64 target.xyz64 initial.txt config.yaml output.txt\n";
    return 2;
  }
  try {
    const DP source = load_xyz64(argv[1]);
    const DP target = load_xyz64(argv[2]);
    const auto initial = load_matrix(argv[3]);
    std::ifstream config(argv[4]);
    if (!config) throw std::runtime_error(std::string("cannot open ") + argv[4]);
    PM::ICP icp;
    icp.loadFromYaml(config);
    const auto T = icp(source, target, initial);
    std::ofstream out(argv[5]);
    if (!out) throw std::runtime_error(std::string("cannot open ") + argv[5]);
    out << std::setprecision(10);
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) out << T(r, c) << (c == 3 ? '\n' : ' ');
    }
    out << "weighted_point_used_ratio " << icp.errorMinimizer->getWeightedPointUsedRatio() << '\n';
    out << "source_points " << source.getNbPoints() << '\n';
    out << "target_points " << target.getNbPoints() << '\n';
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
