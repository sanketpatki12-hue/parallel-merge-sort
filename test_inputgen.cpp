// Tests for the input generator: determinism, per-type properties, checksums, dataset files.
#include "inputgen.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
using namespace inputgen;

static int failures = 0;
// Prints the failing condition and counts failures.
#define CHECK(cond, ...) do { if (!(cond)) { failures++; std::printf("FAIL line %d: %s  ", __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Generate n elements of type t with the given thread count.
static std::vector<int> gen(size_t n, Type t, int threads, uint64_t seed = DEFAULT_SEED) {
  std::vector<int> v(n);
  fill(v.data(), 0, n, n, t, seed, DEFAULT_DUP_K, threads);
  return v;
}

int main() {
  const size_t N = 1000003;
  const char* tmp = "/tmp";

  // Same data for any thread count and when generated in slices; seed changes the data.
  for (int ti = 0; ti < NUM_TYPES; ti++) {
    Type t = (Type)ti;
    auto a1 = gen(N, t, 1), a3 = gen(N, t, 3), a8 = gen(N, t, 8);
    CHECK(a1 == a3 && a1 == a8, "type %s differs across thread counts", type_name(t));
    std::vector<int> c(N);
    size_t cuts[] = {0, 1, 250000, 777777, N};
    for (int k = 0; k < 4; k++) fill(c.data() + cuts[k], cuts[k], cuts[k + 1] - cuts[k], N, t, DEFAULT_SEED, DEFAULT_DUP_K, 4);
    CHECK(a1 == c, "type %s differs when generated in slices", type_name(t));
    auto other = gen(N, t, 2, 7);
    if (t == Type::Uniform || t == Type::Dups || t == Type::Almost)
      CHECK(other != a1, "type %s ignores the seed", type_name(t));
  }

  {
    // Properties of each type.
    auto s = gen(N, Type::Sorted, 2);
    CHECK(std::is_sorted(s.begin(), s.end()) && s[0] == 0 && s[N - 1] == (int)(N - 1), "sorted");
    auto r = gen(N, Type::Reverse, 2);
    CHECK(std::is_sorted(r.rbegin(), r.rend()) && r[0] == (int)(N - 1) && r[N - 1] == 0, "reverse");
    auto d = gen(N, Type::Dups, 2);
    CHECK(*std::min_element(d.begin(), d.end()) >= 0 && *std::max_element(d.begin(), d.end()) < (int)DEFAULT_DUP_K, "dups range");
    std::vector<int> cnt(DEFAULT_DUP_K, 0);
    for (int x : d) cnt[x]++;
    CHECK(*std::min_element(cnt.begin(), cnt.end()) > 0, "dups: every value in [0,K) should appear at n=1e6");
    auto al = gen(N, Type::Almost, 2);
    size_t out = 0;
    for (size_t i = 0; i < N; i++) out += (al[i] != (int)i);
    double frac = (double)out / N;
    CHECK(frac > 0.009 && frac < 0.011, "almost outlier fraction %.4f not ~1%%", frac);
    auto u = gen(N, Type::Uniform, 2);
    size_t neg = std::count_if(u.begin(), u.end(), [](int x) { return x < 0; });
    CHECK(neg > N * 0.49 && neg < N * 0.51, "uniform: ~half should be negative, got %zu", neg);
    auto su = u; std::sort(su.begin(), su.end());
    size_t distinct = std::unique(su.begin(), su.end()) - su.begin();
    CHECK(distinct > N * 0.999, "uniform: too many collisions (%zu distinct)", distinct);
  }

  {
    auto u = gen(N, Type::Uniform, 2);
    // Checksum ignores order and detects a changed multiset.
    Checksum c0 = checksum(u.data(), N, 4);
    auto sorted = u; std::sort(sorted.begin(), sorted.end());
    CHECK(checksum(sorted.data(), N, 1) == c0, "checksum must be order independent / thread independent");
    CHECK(is_sorted_parallel(sorted.data(), N, 3) && !is_sorted_parallel(u.data(), N, 3), "is_sorted_parallel");
    auto lost = sorted; lost[500] = lost[501];
    CHECK(checksum(lost.data(), N) != c0, "checksum must detect a changed multiset");
    auto dd = gen(N, Type::Dups, 2);
    auto dd2 = dd; dd2[10] = (dd2[10] + 1) % (int)DEFAULT_DUP_K;
    CHECK(checksum(dd.data(), N) != checksum(dd2.data(), N), "checksum on duplicate-heavy data");
    CHECK(is_sorted_parallel(nullptr, 0) && is_sorted_parallel(sorted.data(), 1), "is_sorted edge cases");
  }

  // Dataset files: write, load, manifest, verify, and detect a corrupted byte.
  for (int ti = 0; ti < NUM_TYPES; ti++) {
    Type t = (Type)ti;
    std::string path = std::string(tmp) + "/" + default_filename(t, N, DEFAULT_SEED);
    Manifest m = write_dataset(path, t, N, DEFAULT_SEED, DEFAULT_DUP_K, 3);
    auto mem = gen(N, t, 2);
    CHECK(m.cs == checksum(mem.data(), N), "manifest checksum %s", type_name(t));
    std::vector<int> loaded(N);
    Header h = load_dataset(path, loaded.data(), N, 5);
    CHECK(loaded == mem && h.type == t && h.n == N && h.seed == DEFAULT_SEED, "load round trip %s", type_name(t));
    Manifest m2 = read_manifest(path + ".manifest");
    CHECK(m2.cs == m.cs && m2.h.n == N && m2.h.type == t && m2.file == base_name(path), "manifest round trip %s", type_name(t));
    std::string err = verify_dataset(path, 2);
    CHECK(err.empty(), "verify clean file %s: %s", type_name(t), err.c_str());

    FILE* f = std::fopen(path.c_str(), "r+b");
    std::fseek(f, (long)(HEADER_BYTES + 4 * (N / 2) + 1), SEEK_SET);
    int c = std::fgetc(f); std::fseek(f, -1, SEEK_CUR); std::fputc(c ^ 0x40, f); std::fclose(f);
    CHECK(!verify_dataset(path, 2).empty(), "verify must catch a corrupted byte (%s)", type_name(t));

    // Loading with the wrong n must fail.
    std::vector<int> wrong(N - 1);
    bool threw = false;
    try { load_dataset(path, wrong.data(), N - 1, 2); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "load with wrong n must throw");
    std::remove(path.c_str()); std::remove((path + ".manifest").c_str());
  }

  // Tiny sizes.
  for (size_t n : {(size_t)0, (size_t)1, (size_t)2}) {
    std::string path = std::string(tmp) + "/edge_" + std::to_string(n) + ".bin";
    write_dataset(path, Type::Uniform, n);
    std::vector<int> v(n);
    load_dataset(path, v.data(), n, 4);
    CHECK(v == gen(n, Type::Uniform, 1), "edge n=%zu", n);
    CHECK(verify_dataset(path).empty(), "edge verify n=%zu", n);
    std::remove(path.c_str()); std::remove((path + ".manifest").c_str());
  }
  {
    // Dataset larger than one chunk.
    size_t n = CHUNK + 12345;
    std::string path = std::string(tmp) + "/chunky.bin";
    write_dataset(path, Type::Almost, n, 99, 10, 2);
    CHECK(verify_dataset(path, 2).empty(), "multi-chunk verify");
    std::vector<int> v(n), e(n);
    load_dataset(path, v.data(), n, 3);
    fill(e.data(), 0, n, n, Type::Almost, 99, 10, 1);
    CHECK(v == e, "multi-chunk load");
    std::remove(path.c_str()); std::remove((path + ".manifest").c_str());
  }

  {
    bool threw = false;
    // fill rejects bad arguments.
    std::vector<int> v(10);
    try { fill(v.data(), 5, 10, 10, Type::Uniform, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "fill must reject out-of-range slice");
    threw = false;
    try { fill(v.data(), 0, 10, 10, Type::Dups, 1, 0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "fill must reject K=0");
  }

  std::printf(failures == 0 ? "all ok\n" : "%d FAILURES\n", failures);
  return failures == 0 ? 0 : 1;
}
