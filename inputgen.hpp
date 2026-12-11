// Deterministic input generator and dataset files (header + raw little-endian int32) for the sort benchmarks.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace inputgen {

// Settings: 1% outliers in 'almost', K distinct values in 'dups', default seed, 32-byte file header.
constexpr uint32_t GENERATOR_VERSION = 1;
constexpr uint32_t FILE_VERSION = 1;
constexpr uint64_t DEFAULT_SEED = 42;
constexpr uint32_t DEFAULT_DUP_K = 1000;
constexpr uint32_t OUTLIER_PERCENT = 1;
constexpr size_t HEADER_BYTES = 32;
// Sorted/reverse/almost store the index as an int32, so n must fit; CHUNK is the write/verify block size.
constexpr size_t MAX_N_ORDERED = size_t(1) << 31;
constexpr size_t CHUNK = size_t(1) << 24;

// The five input types.
enum class Type : uint32_t { Uniform = 0, Sorted = 1, Reverse = 2, Almost = 3, Dups = 4 };
constexpr int NUM_TYPES = 5;

inline const char* type_name(Type t) {
  switch (t) {
    case Type::Uniform: return "uniform";
    case Type::Sorted:  return "sorted";
    case Type::Reverse: return "reverse";
    // sorted, but about 1% of positions get a random value.
    case Type::Almost:  return "almost";
    // random values in [0,K).
    case Type::Dups:    return "dups";
  }
  return "?";
}
inline bool parse_type(const std::string& s, Type& out) {
  for (int i = 0; i < NUM_TYPES; i++)
    if (s == type_name(static_cast<Type>(i))) { out = static_cast<Type>(i); return true; }
  return false;
}

// splitmix64-style hash: element i depends only on (seed, i), so output does not depend on thread count.
inline uint64_t fin(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
inline uint64_t hash_at(uint64_t seed, uint64_t i) { return fin(seed + (i + 1) * 0x9e3779b97f4a7c15ULL); }
inline uint64_t stream_seed(uint64_t seed, uint64_t salt) { return fin(seed ^ salt); }
// Separate hash streams for 'almost' outlier choice and outlier value.
constexpr uint64_t SALT_OUTLIER = 0x6f75746c69657273ULL;
constexpr uint64_t SALT_VALUE = 0x76616c75655f5f5fULL;

inline int resolve_threads(int t) { return t > 0 ? t : omp_get_max_threads(); }

// Fills out[0,count) with elements [begin, begin+count) of an n-element input.
inline void fill(int* out, size_t begin, size_t count, size_t n, Type t, uint64_t seed,
                 uint32_t K = DEFAULT_DUP_K, int threads = 0) {
  if (begin > n || count > n - begin) throw std::invalid_argument("fill: range outside [0,n)");
  if ((t == Type::Sorted || t == Type::Reverse || t == Type::Almost) && n > MAX_N_ORDERED)
    throw std::invalid_argument("n too large for this type (values must fit in int32)");
  if (t == Type::Dups && K == 0) throw std::invalid_argument("K must be > 0");
  const int th = resolve_threads(threads);
  const uint64_t sOut = stream_seed(seed, SALT_OUTLIER), sVal = stream_seed(seed, SALT_VALUE);
  switch (t) {
    case Type::Uniform:
      #pragma omp parallel for schedule(static) num_threads(th)
      for (size_t j = 0; j < count; j++) out[j] = (int32_t)(uint32_t)(hash_at(seed, begin + j) >> 32);
      break;
    case Type::Sorted:
      #pragma omp parallel for schedule(static) num_threads(th)
      for (size_t j = 0; j < count; j++) out[j] = (int32_t)(begin + j);
      break;
    case Type::Reverse:
      #pragma omp parallel for schedule(static) num_threads(th)
      for (size_t j = 0; j < count; j++) out[j] = (int32_t)(n - 1 - (begin + j));
      break;
    case Type::Almost:
      #pragma omp parallel for schedule(static) num_threads(th)
      for (size_t j = 0; j < count; j++) {
        size_t i = begin + j;
        out[j] = (hash_at(sOut, i) % 100 < OUTLIER_PERCENT)
                     ? (int32_t)(uint32_t)(hash_at(sVal, i) >> 32)
                     : (int32_t)i;
      }
      break;
    case Type::Dups:
      #pragma omp parallel for schedule(static) num_threads(th)
      for (size_t j = 0; j < count; j++) out[j] = (int32_t)((hash_at(seed, begin + j) >> 32) % K);
      break;
  }
}

// Order-independent multiset checksum (sum and xor of hashed values), combinable across chunks.
struct Checksum {
  uint64_t sum = 0, xr = 0;
  void merge(const Checksum& o) { sum += o.sum; xr ^= o.xr; }
  bool operator==(const Checksum& o) const { return sum == o.sum && xr == o.xr; }
  bool operator!=(const Checksum& o) const { return !(*this == o); }
};
inline Checksum checksum(const int* a, size_t n, int threads = 0) {
  const int th = resolve_threads(threads);
  uint64_t s = 0, x = 0;
  #pragma omp parallel for schedule(static) reduction(+ : s) reduction(^ : x) num_threads(th)
  for (size_t i = 0; i < n; i++) {
    uint64_t h = fin((uint64_t)(uint32_t)a[i] + 0x2545f4914f6cdd1dULL);
    s += h;
    x ^= h;
  }
  return Checksum{s, x};
}
// Counts adjacent out-of-order pairs in parallel.
inline bool is_sorted_parallel(const int* a, size_t n, int threads = 0) {
  const int th = resolve_threads(threads);
  size_t bad = 0;
  #pragma omp parallel for schedule(static) reduction(+ : bad) num_threads(th)
  for (size_t i = 1; i < n; i++) bad += (a[i - 1] > a[i]);
  return bad == 0;
}

// 32-byte file header: magic 'PSRT', version, n, seed, type, K.
struct Header {
  uint32_t version = FILE_VERSION;
  uint64_t n = 0, seed = DEFAULT_SEED;
  Type type = Type::Uniform;
  uint32_t K = DEFAULT_DUP_K;
};
inline void check_little_endian() {
  uint16_t x = 1;
  if (*reinterpret_cast<uint8_t*>(&x) != 1) throw std::runtime_error("big-endian host not supported");
}
// Header layout: magic[4] version[4] n[8] seed[8] type[4] K[4].
inline void encode_header(const Header& h, unsigned char b[HEADER_BYTES]) {
  uint32_t t = (uint32_t)h.type;
  std::memcpy(b, "PSRT", 4);
  std::memcpy(b + 4, &h.version, 4);
  std::memcpy(b + 8, &h.n, 8);
  std::memcpy(b + 16, &h.seed, 8);
  std::memcpy(b + 24, &t, 4);
  std::memcpy(b + 28, &h.K, 4);
}
inline Header decode_header(const unsigned char b[HEADER_BYTES]) {
  if (std::memcmp(b, "PSRT", 4) != 0) throw std::runtime_error("bad magic (not a PSRT file)");
  Header h; uint32_t t;
  std::memcpy(&h.version, b + 4, 4);
  std::memcpy(&h.n, b + 8, 8);
  std::memcpy(&h.seed, b + 16, 8);
  std::memcpy(&t, b + 24, 4);
  std::memcpy(&h.K, b + 28, 4);
  if (h.version != FILE_VERSION) throw std::runtime_error("unsupported file version");
  if (t >= (uint32_t)NUM_TYPES) throw std::runtime_error("bad type field");
  h.type = (Type)t;
  return h;
}
inline Header read_header(const std::string& path) {
  check_little_endian();
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  unsigned char b[HEADER_BYTES];
  size_t r = std::fread(b, 1, HEADER_BYTES, f);
  std::fclose(f);
  if (r != HEADER_BYTES) throw std::runtime_error("file too short for header");
  return decode_header(b);
}

// Text sidecar (.manifest) with the dataset parameters and checksum.
struct Manifest { std::string file; Header h; Checksum cs; };
inline std::string hex64(uint64_t v) { char b[19]; std::snprintf(b, sizeof b, "0x%016llx", (unsigned long long)v); return b; }
inline std::string base_name(const std::string& p) { size_t k = p.find_last_of('/'); return k == std::string::npos ? p : p.substr(k + 1); }

inline void write_manifest(const std::string& path, const Manifest& m) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path);
  std::fprintf(f, "format=psrt-manifest-1\ngenerator_version=%u\nfile=%s\ntype=%s\nn=%llu\nseed=%llu\n"
                  "dup_k=%u\noutlier_percent=%u\nbytes=%llu\nchecksum_sum=%s\nchecksum_xor=%s\n",
               GENERATOR_VERSION, m.file.c_str(), type_name(m.h.type), (unsigned long long)m.h.n,
               (unsigned long long)m.h.seed, m.h.K, OUTLIER_PERCENT,
               (unsigned long long)(HEADER_BYTES + 4 * m.h.n), hex64(m.cs.sum).c_str(), hex64(m.cs.xr).c_str());
  if (std::fclose(f) != 0) throw std::runtime_error("error writing " + path);
}
inline Manifest read_manifest(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) throw std::runtime_error("cannot open manifest " + path);
  std::map<std::string, std::string> kv;
  char line[512];
  while (std::fgets(line, sizeof line, f)) {
    std::string s(line);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    size_t eq = s.find('=');
    if (eq != std::string::npos) kv[s.substr(0, eq)] = s.substr(eq + 1);
  }
  std::fclose(f);
  for (const char* k : {"file", "type", "n", "seed", "dup_k", "checksum_sum", "checksum_xor"})
    if (!kv.count(k)) throw std::runtime_error(std::string("manifest missing key: ") + k);
  Manifest m;
  m.file = kv["file"];
  if (!parse_type(kv["type"], m.h.type)) throw std::runtime_error("manifest: bad type");
  m.h.n = std::strtoull(kv["n"].c_str(), nullptr, 10);
  m.h.seed = std::strtoull(kv["seed"].c_str(), nullptr, 10);
  m.h.K = (uint32_t)std::strtoul(kv["dup_k"].c_str(), nullptr, 10);
  m.cs.sum = std::strtoull(kv["checksum_sum"].c_str(), nullptr, 16);
  m.cs.xr = std::strtoull(kv["checksum_xor"].c_str(), nullptr, 16);
  return m;
}

// e.g. uniform_100000000_s42.bin
inline std::string default_filename(Type t, size_t n, uint64_t seed) {
  return std::string(type_name(t)) + "_" + std::to_string(n) + "_s" + std::to_string(seed) + ".bin";
}

// Writes the file in chunks and its manifest; returns the manifest.
inline Manifest write_dataset(const std::string& path, Type t, size_t n, uint64_t seed = DEFAULT_SEED,
                              uint32_t K = DEFAULT_DUP_K, int threads = 0) {
  check_little_endian();
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot create " + path);
  Header h; h.n = n; h.seed = seed; h.type = t; h.K = K;
  unsigned char hb[HEADER_BYTES];
  encode_header(h, hb);
  if (std::fwrite(hb, 1, HEADER_BYTES, f) != HEADER_BYTES) { std::fclose(f); throw std::runtime_error("write failed"); }
  std::vector<int> buf(std::min(n, CHUNK));
  Checksum cs;
  for (size_t b = 0; b < n; b += CHUNK) {
    size_t c = std::min(CHUNK, n - b);
    fill(buf.data(), b, c, n, t, seed, K, threads);
    cs.merge(checksum(buf.data(), c, threads));
    if (std::fwrite(buf.data(), sizeof(int), c, f) != c) { std::fclose(f); throw std::runtime_error("write failed (disk full?)"); }
  }
  if (std::fclose(f) != 0) throw std::runtime_error("close failed (disk full?)");
  Manifest m; m.file = base_name(path); m.h = h; m.cs = cs;
  write_manifest(path + ".manifest", m);
  return m;
}

// Parallel pread into out; each thread first-touches its own part of the array.
inline Header load_dataset(const std::string& path, int* out, size_t n, int threads = 0) {
  Header h = read_header(path);
  if (h.n != n) throw std::runtime_error("load_dataset: n mismatch (file has " + std::to_string(h.n) + ")");
  struct stat st;
  if (stat(path.c_str(), &st) != 0 || (uint64_t)st.st_size != HEADER_BYTES + 4 * h.n)
    throw std::runtime_error("file size does not match header (truncated?)");
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  const int th = resolve_threads(threads);
  int fail = 0;
  #pragma omp parallel num_threads(th) reduction(| : fail)
  {
    size_t T = (size_t)omp_get_num_threads(), t = (size_t)omp_get_thread_num();
    size_t b = n * t / T, e = n * (t + 1) / T;
    char* p = reinterpret_cast<char*>(out + b);
    size_t rem = (e - b) * sizeof(int);
    off_t off = (off_t)(HEADER_BYTES + b * sizeof(int));
    while (rem > 0) {
      ssize_t r = pread(fd, p, rem, off);
      if (r <= 0) { fail = 1; break; }
      p += r; off += r; rem -= (size_t)r;
    }
  }
  close(fd);
  if (fail) throw std::runtime_error("read error on " + path);
  return h;
}

// Checks header, manifest, size, data against regenerated data and checksum. Returns "" if OK, else the problem.
inline std::string verify_dataset(const std::string& path, int threads = 0) {
  try {
    Header h = read_header(path);
    Manifest m = read_manifest(path + ".manifest");
    if (m.h.n != h.n || m.h.seed != h.seed || m.h.type != h.type || m.h.K != h.K)
      return "manifest does not match file header";
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return "cannot stat file";
    if ((uint64_t)st.st_size != HEADER_BYTES + 4 * h.n) return "file size wrong (truncated or extended)";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open file";
    std::fseek(f, (long)HEADER_BYTES, SEEK_SET);
    std::vector<int> a(std::min<size_t>(h.n, CHUNK)), e(a.size());
    Checksum cs;
    for (size_t b = 0; b < h.n; b += CHUNK) {
      size_t c = std::min<size_t>(CHUNK, h.n - b);
      if (std::fread(a.data(), sizeof(int), c, f) != c) { std::fclose(f); return "short read"; }
      fill(e.data(), b, c, h.n, h.type, h.seed, h.K, threads);
      if (std::memcmp(a.data(), e.data(), c * sizeof(int)) != 0) {
        std::fclose(f);
        return "data differs from regenerated data in elements [" + std::to_string(b) + "," + std::to_string(b + c) + ")";
      }
      cs.merge(checksum(a.data(), c, threads));
    }
    std::fclose(f);
    if (cs != m.cs) return "checksum differs from manifest";
    return "";
  } catch (const std::exception& ex) {
    return ex.what();
  }
}

}
