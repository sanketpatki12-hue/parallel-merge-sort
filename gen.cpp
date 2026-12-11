// Command-line front end for the input generator: gen <type|all> <n> [options], gen verify <file>.
#include "inputgen.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace inputgen;

static void usage() {
  std::fprintf(stderr,
    "usage:\n"
    "  gen <uniform|sorted|reverse|almost|dups|all> <n> [--seed S] [--k K] [--out DIR] [--threads T]\n"
    "  gen verify <file.bin> [--threads T]\n"
    "n may be written as 1e8. Defaults: seed=42, K=1000, out=., threads=all.\n");
}

// Accepts counts like 1e8.
static bool parse_n(const char* s, size_t& n) {
  char* end = nullptr;
  double d = std::strtod(s, &end);
  if (end == s || *end != '\0' || !(d >= 0) || d > 4e18 || d != std::floor(d)) return false;
  n = (size_t)d;
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) { usage(); return 2; }
  std::string cmd = argv[1];
  uint64_t seed = DEFAULT_SEED;
  uint32_t K = DEFAULT_DUP_K;
  std::string out = ".";
  int threads = 0;
  std::vector<std::string> pos;
  // Parse options; anything else is a positional argument.
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if ((a == "--seed" || a == "--k" || a == "--out" || a == "--threads") && i + 1 < argc) {
      std::string v = argv[++i];
      if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
      else if (a == "--k") K = (uint32_t)std::strtoul(v.c_str(), nullptr, 10);
      else if (a == "--out") out = v;
      else threads = std::atoi(v.c_str());
    } else if (a.rfind("--", 0) == 0) { usage(); return 2; }
    else pos.push_back(a);
  }
  try {
    // verify: re-check a dataset file against its manifest.
    if (cmd == "verify") {
      if (pos.size() != 1) { usage(); return 2; }
      std::string err = verify_dataset(pos[0], threads);
      if (err.empty()) { std::printf("OK   %s\n", pos[0].c_str()); return 0; }
      std::printf("FAIL %s: %s\n", pos[0].c_str(), err.c_str());
      return 1;
    }
    if (pos.size() != 1) { usage(); return 2; }
    size_t n;
    if (!parse_n(pos[0].c_str(), n)) { std::fprintf(stderr, "bad n: %s\n", pos[0].c_str()); return 2; }
    // Generate one type, or all five.
    std::vector<Type> types;
    if (cmd == "all") for (int t = 0; t < NUM_TYPES; t++) types.push_back((Type)t);
    else { Type t; if (!parse_type(cmd, t)) { usage(); return 2; } types.push_back(t); }
    for (Type t : types) {
      std::string path = out + "/" + default_filename(t, n, seed);
      Manifest m = write_dataset(path, t, n, seed, K, threads);
      std::printf("wrote %s  (checksum %s %s)\n", path.c_str(), hex64(m.cs.sum).c_str(), hex64(m.cs.xr).c_str());
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  return 0;
}
