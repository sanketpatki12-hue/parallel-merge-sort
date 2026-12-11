#!/bin/bash
# IPS4o comparison on one node; psort and gnu_parallel are re-run in the same process.
set -u
DATA=${DATA:-$HOME/psort/data}
# Pin one thread per core.
export OMP_PLACES=cores OMP_PROC_BIND=close
# bench wrapper using the IPS4o build.
B() { stdbuf -oL ./bench_ips4o --data "$DATA" --runs 5 --warmup 1 --note "ips4o comparison, $(hostname)" "$@"; }
echo "== node: $(hostname) cpus: $(nproc)"
echo "== STAGE I1: uniform 1e8 thread sweep"
B --types uniform --sizes 1e8 --threads 1,2,4,8,16,32,64 --algos ips4o,psort,gnu_parallel --out ips4o_sweep.csv
echo "== STAGE I2: all input types 1e7"
B --types all --sizes 1e7 --threads 1,8,64 --algos ips4o,psort,gnu_parallel --out ips4o_types.csv
echo "== STAGE I3: uniform 5e8"
B --types uniform --sizes 5e8 --threads 1,8,64 --algos ips4o,psort,gnu_parallel --out ips4o_5e8.csv
echo "== DONE"
