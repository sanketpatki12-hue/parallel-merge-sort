// Benchmark harness: loads generated datasets, times each algorithm/thread/cutoff setting, checks every output
// against std::sort, and appends one CSV row per setting (plus a .meta.txt with node and environment info).
#include "inputgen.hpp"
#include "psort.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifndef NO_GNU_PARALLEL
#include <parallel/algorithm>
#endif
#ifdef HAVE_IPS4O
#include <ips4o.hpp>
#endif

using namespace inputgen;
using clk = std::chrono::steady_clock;

static std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out; std::string cur;
  for (char ch : s) { if (ch == c) { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur += ch; }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

// Parses counts like 1e8, 2^15 or plain integers.
static bool parse_num(const std::string& s, size_t& out) {
  size_t caret = s.find('^');
  if (caret != std::string::npos) {
    double b = std::strtod(s.substr(0, caret).c_str(), nullptr), e = std::strtod(s.substr(caret + 1).c_str(), nullptr);
    if (b <= 0 || e < 0 || e > 62) return false;
    out = (size_t)std::llround(std::pow(b, e)); return true;
  }
  char* end = nullptr; double d = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || d < 0 || d != std::floor(d) || d > 4e18) return false;
  out = (size_t)d; return true;
}
static std::string getenv_s(const char* k) { const char* v = std::getenv(k); return v ? v : ""; }
static std::string hostname_s() { char b[256] = {0}; gethostname(b, sizeof b - 1); return b; }
// CPU model name from /proc/cpuinfo.
static std::string cpu_model() {
  std::ifstream f("/proc/cpuinfo"); std::string line;
  while (std::getline(f, line))
    if (line.rfind("model name", 0) == 0) { size_t c = line.find(':'); if (c != std::string::npos) return line.substr(c + 2); }
  return "unknown";
}
static std::string utc_stamp() {
  std::time_t t = std::time(nullptr); char b[32]; std::strftime(b, sizeof b, "%Y%m%dT%H%M%SZ", std::gmtime(&t)); return b;
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static double stdev(const std::vector<double>& v) {
  if (v.size() < 2) return 0;
  double m = 0; for (double x : v) m += x; m /= v.size();
  double s = 0; for (double x : v) s += (x - m) * (x - m);
  return std::sqrt(s / (v.size() - 1));
}

// Owning int array from malloc (pages are first touched later by the threads that use them).
struct Buf {
  int* p = nullptr;
  explicit Buf(size_t n) { p = (int*)std::malloc(std::max<size_t>(n, 1) * sizeof(int)); if (!p) throw std::bad_alloc(); }
  ~Buf() { std::free(p); }
  Buf(const Buf&) = delete; Buf& operator=(const Buf&) = delete;
};

// Parallel copy so each thread first-touches its part of dst.
static void copy_in(int* dst, const int* src, size_t n, int p) {
  #pragma omp parallel num_threads(p)
  {
    size_t T = (size_t)omp_get_num_threads(), t = (size_t)omp_get_thread_num();
    size_t b = n * t / T, e = n * (t + 1) / T;
    std::memcpy(dst + b, src + b, (e - b) * sizeof(int));
  }
}
static bool equal_parallel(const int* a, const int* b, size_t n, int p) {
  size_t bad = 0;
  #pragma omp parallel for schedule(static) reduction(+ : bad) num_threads(p)
  for (size_t i = 0; i < n; i++) bad += (a[i] != b[i]);
  return bad == 0;
}

// An algorithm to benchmark: parallel/needs-scratch flags and the function to run.
struct Algo {
  std::string name;
  bool parallel;
  bool uses_cutoffs;
  bool needs_tmp;
  std::function<void(int*, int*, size_t, int)> run;
};

// Registered algorithms (std_sort is the baseline and reference).
static std::vector<Algo> make_algos() {
  std::vector<Algo> v;
  v.push_back({"std_sort", false, false, false, [](int* a, int*, size_t n, int) { std::sort(a, a + n); }});
  v.push_back({"psort", true, true, true, [](int* a, int* tmp, size_t n, int p) { psort(a, tmp, n, p); }});

  // V1 (copy-back, serial merge) and V4 (std::sort leaves of 4096).
  v.push_back({"psort_v1", true, true, true, [](int* a, int* tmp, size_t n, int p) { psort_v1(a, tmp, n, p); }});
  v.push_back({"psort_v4", true, true, true, [](int* a, int* tmp, size_t n, int p) { psort_v4(a, tmp, n, p, 4096); }});
#ifndef NO_GNU_PARALLEL
  // GNU parallel-mode sort with the multiway merge sort.
  v.push_back({"gnu_parallel", true, false, false, [](int* a, int*, size_t n, int p) {
    __gnu_parallel::sort(a, a + n, std::less<int>(), __gnu_parallel::multiway_mergesort_tag(p));
  }});
#endif
#ifdef HAVE_IPS4O
  v.push_back({"ips4o", true, false, false, [](int* a, int*, size_t n, int p) {

    // IPS4o runs sequentially when p < 2.
    ips4o::parallel::sort(a, a + n, std::less<int>(), p);
  }});
#endif
#ifdef BENCH_SELFTEST
  // Self-test only: a deliberately wrong sort the harness must reject.
  v.push_back({"broken_test", false, false, false, [](int* a, int*, size_t n, int) {
    std::sort(a, a + n); if (n >= 4) std::swap(a[1], a[n - 2]);
  }});
#endif
  return v;
}

// One setting to run, and its result.
struct Cfg { std::string algo; int threads; bool has_cut; size_t tc, mc; };
struct Result { Cfg cfg; std::vector<double> t; bool correct; double med; };

struct Options {
  std::string data = ".", out = "results.csv", note;
  std::vector<std::string> types, algos;
  std::vector<size_t> sizes, threads, tcs, mcs;
  int runs = 5, warmup = 1; uint64_t seed = DEFAULT_SEED;
  bool dry = false, oversub = false;
};

// Command-line help.
static void usage() {
  std::fprintf(stderr,
    "usage: bench [--data DIR] [--types uniform,sorted,reverse,almost,dups|all] [--sizes 1e7,1e8]\n"
    "             [--threads 1,2,4,8,16,32,64] [--algos psort,psort_v1,psort_v4,gnu_parallel,ips4o] [--runs 5] [--warmup 1]\n"
    "             [--task-cutoffs 2^12,2^15] [--merge-cutoffs 2^14,2^17] [--seed 42]\n"
    "             [--out results.csv] [--note TEXT] [--allow-oversubscribe] [--dry-run]\n"
    "std_sort (the baseline/reference) always runs. Datasets come from `gen` (DIR/<type>_<n>_s<seed>.bin).\n");
}

// Expands algorithms x threads x cutoffs into settings; skips more threads than cores unless allowed.
static std::vector<Cfg> configs_for(const Options& o, const std::vector<Algo>& algos, int procs, std::vector<std::string>* skipped) {
  std::vector<Cfg> cs;
  for (const std::string& name : o.algos) {
    const Algo* a = nullptr; for (const Algo& x : algos) if (x.name == name) a = &x;
    if (!a || a->name == "std_sort") continue;
    for (size_t p : o.threads) {
      if (!a->parallel && p != 1) continue;
      if ((int)p > procs && !o.oversub) { if (skipped) skipped->push_back(name + " p=" + std::to_string(p)); continue; }
      if (a->uses_cutoffs) {
        std::vector<size_t> tcs = o.tcs, mcs = o.mcs;
        if (tcs.empty()) tcs.push_back(1u << 15);
        if (mcs.empty()) mcs.push_back(1u << 17);
        for (size_t tc : tcs) for (size_t mc : mcs) cs.push_back({name, (int)p, true, tc, mc});
      } else cs.push_back({name, (int)p, false, 0, 0});
    }
  }
  return cs;
}

// Options and their defaults.
int main(int argc, char** argv) {
  Options o;
  o.algos = {"psort"}; o.sizes = {10000000}; o.threads = {1, 2, 4, 8, 16, 32, 64};
  for (int t = 0; t < NUM_TYPES; t++) o.types.push_back(type_name((Type)t));
  std::vector<Algo> algos = make_algos();

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> std::string { if (i + 1 >= argc) { usage(); std::exit(2); } return argv[++i]; };
    auto nums = [&](const std::string& s) { std::vector<size_t> r; for (auto& x : split(s, ',')) { size_t n; if (!parse_num(x, n)) { std::fprintf(stderr, "bad number: %s\n", x.c_str()); std::exit(2); } r.push_back(n); } return r; };
    // Parse the command line.
    if (a == "--data") o.data = val();
    else if (a == "--out") o.out = val();
    else if (a == "--note") o.note = val();
    else if (a == "--types") { std::string s = val(); if (s != "all") { o.types = split(s, ','); } }
    else if (a == "--algos") o.algos = split(val(), ',');
    else if (a == "--sizes") o.sizes = nums(val());
    else if (a == "--threads") o.threads = nums(val());
    else if (a == "--task-cutoffs") o.tcs = nums(val());
    else if (a == "--merge-cutoffs") o.mcs = nums(val());
    else if (a == "--runs") o.runs = std::atoi(val().c_str());
    else if (a == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (a == "--seed") o.seed = std::strtoull(val().c_str(), nullptr, 10);
    else if (a == "--dry-run") o.dry = true;
    else if (a == "--allow-oversubscribe") o.oversub = true;
    else { usage(); return 2; }
  }
  if (o.runs < 1 || o.warmup < 0) { std::fprintf(stderr, "--runs must be >= 1 and --warmup >= 0\n"); return 2; }
  for (const std::string& t : o.types) { Type x; if (!parse_type(t, x)) { std::fprintf(stderr, "unknown type: %s\n", t.c_str()); return 2; } }
  for (const std::string& n : o.algos) { bool ok = false; for (const Algo& a : algos) ok |= (a.name == n); if (!ok) { std::fprintf(stderr, "unknown or not-compiled-in algo: %s\n", n.c_str()); return 2; } }
  for (size_t n : o.sizes) if (n < 1) { std::fprintf(stderr, "sizes must be >= 1\n"); return 2; }
  std::sort(o.threads.begin(), o.threads.end());

  // Print the run plan; --dry-run stops here.
  const int procs = omp_get_num_procs();
  std::vector<std::string> skipped;
  std::vector<Cfg> cfgs = configs_for(o, algos, procs, &skipped);
  const size_t per_dataset = 1 + cfgs.size();
  const size_t total_sorts = o.types.size() * o.sizes.size() * per_dataset * (size_t)(o.runs + o.warmup);
  std::printf("plan: %zu types x %zu sizes x %zu configs (incl. std_sort baseline) x %d runs (%d warm-up + %d timed) = %zu sort executions\n",
              o.types.size(), o.sizes.size(), per_dataset, o.runs + o.warmup, o.warmup, o.runs, total_sorts);
  for (auto& s : skipped) std::printf("skipping %s: more threads than the %d visible cores (use --allow-oversubscribe to force)\n", s.c_str(), procs);
  if (o.dry) return 0;

  // Write the .meta.txt: node, CPU, compiler, relevant environment variables.
  const std::string run_id = utc_stamp() + "_" + std::to_string((long)getpid());
  const std::string host = hostname_s(), slurm = getenv_s("SLURM_JOB_ID");
  {
    std::ofstream m(o.out + ".meta.txt", std::ios::app);
    m << "run_id=" << run_id << "\nhost=" << host << "\ncpu=" << cpu_model()
      << "\ncores_visible=" << procs << "\nomp_max_threads=" << omp_get_max_threads()
      << "\ncompiler=" << __VERSION__ << "\nopenmp_macro=" << _OPENMP
#ifdef NDEBUG
      << "\nndebug=1"
#endif
      << "\nnote=" << o.note << "\ncmdline=";
    for (int i = 0; i < argc; i++) m << argv[i] << (i + 1 < argc ? " " : "");
    for (const char* k : {"OMP_PLACES", "OMP_PROC_BIND", "OMP_NUM_THREADS", "GOMP_CPU_AFFINITY", "SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_ON_NODE", "SLURM_JOB_PARTITION"})
      m << "\n" << k << "=" << getenv_s(k);
    m << "\n---\n";
  }
  // Open the CSV (append) and write the header if it is new.
  bool new_file; { struct stat st; new_file = (stat(o.out.c_str(), &st) != 0 || st.st_size == 0); }
  std::ofstream csv(o.out, std::ios::app);
  if (!csv) { std::fprintf(stderr, "cannot open %s for writing\n", o.out.c_str()); return 1; }
  if (new_file) csv << "run_id,algo,type,n,seed,threads,task_cutoff,merge_cutoff,warmup,runs,median_s,min_s,max_s,mean_s,stdev_s,runs_s,correct,host,slurm_job_id\n";

  const Algo* baseline = nullptr; for (const Algo& a : algos) if (a.name == "std_sort") baseline = &a;
  int exit_code = 0;
  const int maxp = std::max(1, omp_get_max_threads());

  // For each dataset: load it, verify its checksum, run the baseline, then every setting.
  for (const std::string& tname : o.types) {
    Type type = Type::Uniform; parse_type(tname, type);
    for (size_t n : o.sizes) {
      try {
        const std::string path = o.data + "/" + default_filename(type, n, o.seed);
        std::printf("\n=== %s  n=%zu  (%s) ===\n", tname.c_str(), n, path.c_str());
        // Load the dataset and check it against its manifest checksum.
        Manifest man = read_manifest(path + ".manifest");
        Buf master(n), ref(n);
        load_dataset(path, master.p, n, maxp);
        Checksum input_cs = checksum(master.p, n, maxp);
        if (input_cs != man.cs) throw std::runtime_error("master checksum != manifest (corrupt dataset file)");

        std::vector<Result> results;
        // Write one CSV row and print one line.
        auto record = [&](const Result& r) {
          const std::vector<double>& t = r.t;
          double mn = *std::min_element(t.begin(), t.end()), mx = *std::max_element(t.begin(), t.end());
          double mean = 0; for (double x : t) mean += x; mean /= t.size();
          csv << run_id << ',' << r.cfg.algo << ',' << tname << ',' << n << ',' << o.seed << ',' << r.cfg.threads << ',';
          if (r.cfg.has_cut) csv << r.cfg.tc << ',' << r.cfg.mc; else csv << ',';
          csv << ',' << o.warmup << ',' << o.runs << ',' << std::setprecision(9) << r.med << ',' << mn << ',' << mx << ',' << mean << ',' << stdev(t) << ',';
          for (size_t i = 0; i < t.size(); i++) csv << (i ? ";" : "") << t[i];
          csv << ',' << (r.correct ? 1 : 0) << ',' << host << ',' << slurm << std::endl;
          results.push_back(r);
          std::printf("  %-13s p=%-3d%s median %10.4f s   (min %.4f max %.4f)  %s\n", r.cfg.algo.c_str(), r.cfg.threads,
                      r.cfg.has_cut ? (" tc=" + std::to_string(r.cfg.tc) + " mc=" + std::to_string(r.cfg.mc)).c_str() : "",
                      r.med, mn, mx, r.correct ? "ok" : "*** INCORRECT OUTPUT ***");
          if (!r.correct) exit_code = 1;
        };

        // Warm-up + timed runs; each run starts from a fresh copy of the input and only the sort call is timed.
        auto run_cfg = [&](const Algo& alg, const Cfg& cfg, int* work, bool is_baseline) {
          Buf aux(alg.needs_tmp ? n : 1);
          if (cfg.has_cut) psort_set_cutoffs(cfg.tc, cfg.mc);
          std::vector<double> times; bool all_ok = true;
          for (int r = 0; r < o.warmup + o.runs; r++) {
            copy_in(work, master.p, n, cfg.threads);
            auto t0 = clk::now();
            alg.run(work, aux.p, n, cfg.threads);
            auto t1 = clk::now();
            // Baseline output must be sorted with the right checksum; every other output must equal the baseline.
            bool ok = is_baseline ? (is_sorted_parallel(work, n, cfg.threads) && checksum(work, n, cfg.threads) == man.cs)
                                  : equal_parallel(work, ref.p, n, cfg.threads);
            all_ok &= ok;
            if (r >= o.warmup) times.push_back(std::chrono::duration<double>(t1 - t0).count());
          }
          Result res{cfg, times, all_ok, median(times)};
          record(res);
          return all_ok;
        };

        // The baseline run produces the reference array.
        if (!run_cfg(*baseline, Cfg{"std_sort", 1, false, 0, 0}, ref.p, true))
          throw std::runtime_error("baseline std_sort output failed its own sortedness/checksum check; skipping this dataset");

        for (const Cfg& cfg : cfgs) {
          const Algo* alg = nullptr; for (const Algo& x : algos) if (x.name == cfg.algo) alg = &x;
          Buf work(n);
          run_cfg(*alg, cfg, work.p, false);
        }

        // Summary table: speedup is over the same algorithm's 1-thread time.
        double tstd = results.front().med;
        std::printf("  -- summary (n=%zu, %s): speedup = own 1-thread / p-thread; vs_std = std::sort / this --\n", n, tname.c_str());
        std::printf("  %-13s %4s %9s %9s %10s %8s %8s %7s\n", "algo", "p", "tc", "mc", "median_s", "speedup", "eff", "vs_std");
        for (const Result& r : results) {
          double t1 = -1;
          for (const Result& q : results)
            if (q.cfg.algo == r.cfg.algo && q.cfg.threads == 1 && q.cfg.tc == r.cfg.tc && q.cfg.mc == r.cfg.mc) t1 = q.med;
          char sp[16] = "   -", ef[16] = "   -";
          if (t1 > 0) { std::snprintf(sp, sizeof sp, "%.2f", t1 / r.med); std::snprintf(ef, sizeof ef, "%.2f", t1 / r.med / r.cfg.threads); }
          std::printf("  %-13s %4d %9s %9s %10.4f %8s %8s %7.2f\n", r.cfg.algo.c_str(), r.cfg.threads,
                      r.cfg.has_cut ? std::to_string(r.cfg.tc).c_str() : "-", r.cfg.has_cut ? std::to_string(r.cfg.mc).c_str() : "-",
                      r.med, sp, ef, tstd / r.med);
        }
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR (%s, n=%zu): %s\n", tname.c_str(), n, ex.what());
        exit_code = 1;
      }
    }
  }
  std::printf("\ndone. results appended to %s (run_id %s)\n", o.out.c_str(), run_id.c_str());
  return exit_code;
}
