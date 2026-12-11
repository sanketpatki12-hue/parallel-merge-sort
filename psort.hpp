#pragma once
#include <cstddef>

// Sort a[0,n) with p threads; tmp is scratch of n ints.
void psort(int* a, int* tmp, std::size_t n, int p);

// Set the task and merge cutoffs (in elements).
void psort_set_cutoffs(std::size_t task_cutoff, std::size_t merge_cutoff);

// Comparison versions with the same interface (V4 also takes the leaf size).
void psort_v1(int* a, int* tmp, std::size_t n, int p);
void psort_v4(int* a, int* tmp, std::size_t n, int p, std::size_t leaf);
