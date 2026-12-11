#!/bin/bash
# Final experiments on one 64-core node; each stage writes its own CSV.
set -u
DATA=${DATA:-$HOME/psort/data}; mkdir -p "$DATA"
# Pin one thread per core.
export OMP_PLACES=cores OMP_PROC_BIND=close
T=1,2,4,8,16,32,64
NOTE="final runs, g++ -O3 -fopenmp, $(hostname)"
# bench wrapper with common options.
B() { stdbuf -oL ./bench --data "$DATA" --runs 5 --warmup 1 --note "$NOTE" "$@"; }

echo "== node: $(hostname)  cpus: $(nproc)  gcc: $(g++ --version | head -1)"
# Generate datasets if missing.
[ -f "$DATA/uniform_100000000_s42.bin" ] || ./gen all 1e8 --out "$DATA"
[ -f "$DATA/uniform_10000000_s42.bin" ]  || ./gen all 1e7 --out "$DATA"

# V2 is psort with the merge cutoff above n (serial merge).
echo "== STAGE 1: ablation V1/V2/V3/V4 + GNU, uniform 1e8 (V2 = psort with merge cutoff above n)"
B --types uniform --sizes 1e8 --threads 1,8,64 --algos psort,psort_v1,psort_v4,gnu_parallel --out ablation.csv
B --types uniform --sizes 1e8 --threads 1,8,64 --algos psort --task-cutoffs 2^15 --merge-cutoffs 2^27 --out ablation_v2.csv

# One process per repeat gives fresh allocations.
echo "== STAGE 2: three independent repeats of the thread sweep (fresh process = fresh allocations)"
for r in 1 2 3; do
  B --types uniform --sizes 1e8 --threads $T --algos psort,gnu_parallel --out repeat_$r.csv
done

echo "== STAGE 3: all input types, 1e7, psort + V4 + GNU"
B --types all --sizes 1e7 --threads 1,8,64 --algos psort,psort_v4,gnu_parallel --out types_final.csv

echo "== STAGE 4 (optional, long): n=5e8 uniform"
[ -f "$DATA/uniform_500000000_s42.bin" ] || ./gen uniform 5e8 --out "$DATA"
B --types uniform --sizes 5e8 --threads 1,8,64 --algos psort,gnu_parallel --out big_5e8.csv
echo "== DONE"
