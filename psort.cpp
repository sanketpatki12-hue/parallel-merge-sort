// Task-based parallel merge sort for int arrays (OpenMP). Also contains the V1 and V4 comparison versions.
#include <omp.h>
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
using std::size_t;
// Default cutoffs; both can be changed at run time with psort_set_cutoffs().
#ifndef TASK_CUTOFF
#define TASK_CUTOFF (1u << 15)
#endif
#ifndef MERGE_CUTOFF
#define MERGE_CUTOFF (1u << 17)
#endif
// Ranges of this size or smaller use insertion sort.
static constexpr size_t BASE = 32;

static size_t g_task_cutoff = TASK_CUTOFF, g_merge_cutoff = MERGE_CUTOFF;

// V4 only: ranges up to this size use std::sort (0 = off).
static size_t g_leaf = 0;
// Sets the task cutoff (split into tasks above it) and merge cutoff (parallel merge above it).
void psort_set_cutoffs(size_t task_cutoff, size_t merge_cutoff) {
  g_task_cutoff = task_cutoff;
  g_merge_cutoff = merge_cutoff;
}

static void insertion(int* p, size_t n) {
  for (size_t i = 1; i < n; i++) { int x = p[i]; size_t j = i;
    while (j > 0 && p[j-1] > x) { p[j] = p[j-1]; j--; } p[j] = x; }
}

// Parallel merge of sorted runs a and b into out. Splits at the median of the larger run.
static void pmerge(const int* a, size_t na, const int* b, size_t nb, int* out) {
  if (na < nb) { std::swap(a, b); std::swap(na, nb); }
  if (na + nb <= g_merge_cutoff) { std::merge(a, a + na, b, b + nb, out); return; }
  // Median of a, and where it falls in b; it goes straight to its final slot.
  size_t ma = na / 2;
  size_t mb = std::lower_bound(b, b + nb, a[ma]) - b;
  out[ma + mb] = a[ma];
  // The two halves are independent merges; one runs as a task.
  #pragma omp task
  pmerge(a, ma, b, mb, out);
  pmerge(a + ma + 1, na - ma - 1, b + mb, nb - mb, out + ma + mb + 1);
}

// Ping-pong sort. src and dst hold the same data on [lo,hi) on entry; dst is sorted on exit.
static void msort(int* src, int* dst, size_t lo, size_t hi) {
  size_t n = hi - lo;
  if (n <= BASE) { insertion(dst + lo, n); return; }
  if (n <= g_leaf) { std::sort(dst + lo, dst + hi); return; }
  // Children get (dst, src) swapped, so their sorted output lands in src.
  size_t mid = lo + n / 2;
  if (n > g_task_cutoff) {
    #pragma omp task
    msort(dst, src, lo, mid);
    msort(dst, src, mid, hi);
    #pragma omp taskwait
  } else { msort(dst, src, lo, mid); msort(dst, src, mid, hi); }
  // Merge the two sorted halves from src into dst.
  if (n > g_merge_cutoff) {
    #pragma omp taskgroup
    pmerge(src + lo, mid - lo, src + mid, hi - mid, dst + lo);
  } else std::merge(src + lo, src + mid, src + mid, src + hi, dst + lo);
}

// Sorts a in place using tmp (n ints of scratch) and p threads.
void psort(int* a, int* tmp, size_t n, int p) {
  #pragma omp parallel num_threads(p)
  {
    // Parallel copy into tmp; also first-touches tmp with the threads that use it.
    #pragma omp for schedule(static)
    for (size_t i = 0; i < n; i++) tmp[i] = a[i];
    #pragma omp single
    msort(tmp, a, 0, n);
  }
}

// V4: V3 with std::sort for ranges up to `leaf` elements.
void psort_v4(int* a, int* tmp, size_t n, int p, size_t leaf) {
  g_leaf = leaf;
  psort(a, tmp, n, p);
  g_leaf = 0;
}

// V1: sort halves in place, serial merge into tmp, then copy back.
static void msort_v1(int* a, int* tmp, size_t lo, size_t hi) {
  size_t n = hi - lo;
  if (n <= BASE) { insertion(a + lo, n); return; }
  size_t mid = lo + n / 2;
  if (n > g_task_cutoff) {
    #pragma omp task
    msort_v1(a, tmp, lo, mid);
    msort_v1(a, tmp, mid, hi);
    #pragma omp taskwait
  } else { msort_v1(a, tmp, lo, mid); msort_v1(a, tmp, mid, hi); }
  std::merge(a + lo, a + mid, a + mid, a + hi, tmp + lo);
  // Copy-back that the ping-pong version avoids.
  std::copy(tmp + lo, tmp + hi, a + lo);
}
void psort_v1(int* a, int* tmp, size_t n, int p) {
  #pragma omp parallel num_threads(p)
  {
    #pragma omp for schedule(static)
    for (size_t i = 0; i < n; i++) tmp[i] = a[i];
    #pragma omp single
    msort_v1(a, tmp, 0, n);
  }
}

// Self-test against std::sort: sizes, input patterns and thread counts.
#ifdef TEST
int main() {
  std::mt19937 g(7); bool ok = true;
  for (int p : {1, 2, 4, 8}) for (size_t n : {0,1,2,31,33,100,1000,32769,1000003}) for (int kind = 0; kind < 5; kind++) {
    std::vector<int> v(n), t(n);
    for (size_t i = 0; i < n; i++)
      v[i] = kind==0 ? (int)g() : kind==1 ? (int)i : kind==2 ? (int)(n-i) : kind==3 ? (int)(g()%4) : (int)(i + (g()%50 == 0 ? g()%1000 : 0));
    auto ref = v; std::sort(ref.begin(), ref.end());
    auto v1 = v, v4 = v;
    psort(v.data(), t.data(), n, p);
    if (v != ref) { ok = false; printf("FAIL p=%d n=%zu kind=%d\n", p, n, kind); }
    psort_v1(v1.data(), t.data(), n, p);
    if (v1 != ref) { ok = false; printf("FAIL v1 p=%d n=%zu kind=%d\n", p, n, kind); }
    psort_v4(v4.data(), t.data(), n, p, 4096);
    if (v4 != ref) { ok = false; printf("FAIL v4 p=%d n=%zu kind=%d\n", p, n, kind); }
  }
  printf(ok ? "all ok\n" : "failures\n");
}
#endif
