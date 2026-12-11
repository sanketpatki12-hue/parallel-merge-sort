# Parallel Merge Sort on Shared Memory (CS 450/550, NAU)

A task-based parallel merge sort in C++17 / OpenMP (`psort`), with ping-pong buffers and a parallel
median-split merge, benchmarked against `std::sort` (baseline and correctness reference) and GNU
parallel-mode sort on NAU's Monsoon cluster.

Team: Divya Sai Asanvitha Gundala, Alexander John LaPean, Sanket Patki, Alexia Rodriguez, Jacob Wilson.

Project context, design, results and limitations are in `report/final_report.pdf` and below; the source
files carry short comments describing the code.

## Headline results (node cn8, 2x AMD EPYC 7542, 64 cores; uniform random int32, n = 1e8)
| | 1 thread | 8 threads | 64 threads |
|---|---|---|---|
| `std::sort` | 9.23 s | | |
| `psort` (V3) | 10.9 s | 1.7 s (6.2x) | 0.34 s (31.7x) |
| GNU parallel sort | 9.3 s | 1.3 s (7.1x) | 0.18 s (52.9x) |
| IPS4o (node cn6, one sweep) | 2.94 s | 0.39 s (7.5x) | 0.062 s (47.3x) |

Speedup is over each program's own 1-thread time (median of 3 separate sweeps). The parallel merge is the
largest single win (5.5x at 64 threads over a serial merge). IPS4o (external reference, in-place sample sort) is about 5x faster than `psort` at 64 threads. `psort` scales poorly on already-sorted
input and trails GNU's sort; the reasons in the report are hypotheses. All results are from one node.
Not done: hardware counters, tuning of cutoffs/leaf size together, repeats of the IPS4o runs.

## Files
| File | What it is |
|---|---|
| `psort.cpp`, `psort.hpp` | The algorithm (V3), plus V1 (`psort_v1`, copy-back + serial merge) and V4 (`psort_v4`, `std::sort` leaves). `-DTEST` builds its own tests. |
| `inputgen.hpp`, `gen.cpp` | Deterministic input generator (5 types, int32), dataset files with manifests and checksums. |
| `bench.cpp` | Benchmark harness: warm-up + timed runs, verifies every output, writes CSV + `.meta.txt`. |
| `test_inputgen.cpp` | Tests for the generator. |
| `Makefile` | `make gen bench`; `make test` (needs ASan: skip on Monsoon compute nodes); `make bench_ips4o`. |
| `run_final.sh` | Every experiment in the report, in stages, one CSV per stage. |
| `run_ips4o.sh` | IPS4o comparison (see below). |
| `results/` | Raw CSVs, `.meta.txt` (node/CPU/compiler/env), `final.log`, and the analysis/figure scripts. `prelim.csv`, `p4check.csv`, `cutoffs.csv` are the earlier preliminary runs on node cn16 (same CPU model). |
| `report/` | Final report (LaTeX + PDF + figures) and the submitted preliminary report (PDF). |

## Build and run (on a Monsoon compute node, not a login node)
```
srun -p core -c 64 --exclusive --time=06:00:00 --pty bash
make gen bench                                   # g++ >= 9 with OpenMP; we used GCC 14.3.1
export DATA=$HOME/psort/data && mkdir -p $DATA
export OMP_PLACES=cores OMP_PROC_BIND=close
bash run_final.sh 2>&1 | stdbuf -oL tee final.log   # ~30 min; writes ablation.csv, repeat_*.csv, types_final.csv, big_5e8.csv
./bench --help                                    # single experiments, e.g. --task-cutoffs 2^12,2^15 --merge-cutoffs 2^17
```
The big `.bin` data files are not committed: `./gen all 1e8 --out $DATA` recreates them exactly from the seed.
Figures: `cd results && python3 make_figs_final.py` (needs matplotlib), then copy the PDFs into `report/`.

## IPS4o
`bench.cpp` runs IPS4o (`--algos ips4o`) when built with `make bench_ips4o IPS4O=<clone of github.com/ips4o/ips4o> TBB=<tbb prefix>`.
It needs Intel TBB and 128-bit atomics (`-mcx16 -latomic`). On Monsoon we got TBB with `pip install --user tbb-devel`
(prefix `$HOME/.local`, and `export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH`).
`run_ips4o.sh` runs the comparison (it also re-runs `psort` and GNU sort in the same process); results are in
`results/ips4o_*.csv` (node cn6, one sweep, no repeats).
