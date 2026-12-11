# Targets: all (gen, bench), test, bench_ips4o, clean.
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra

all: gen bench

# bench with IPS4o: header-only library, plus TBB and 128-bit atomics.
# Usage: make bench_ips4o IPS4O=<clone dir> [TBB=<install prefix>]
IPS4O ?= $(HOME)/ips4o
TBB_FLAGS = $(if $(TBB),-I$(TBB)/include -L$(TBB)/lib -L$(TBB)/lib64 -Wl$(,)-rpath$(,)$(TBB)/lib -Wl$(,)-rpath$(,)$(TBB)/lib64,)
, := ,
bench_ips4o: bench.cpp psort.cpp psort.hpp inputgen.hpp
	$(CXX) $(CXXFLAGS) -mcx16 -DHAVE_IPS4O -I$(IPS4O)/include $(TBB_FLAGS) bench.cpp psort.cpp -o bench_ips4o -ltbb -latomic

gen: gen.cpp inputgen.hpp
	$(CXX) $(CXXFLAGS) gen.cpp -o gen

bench: bench.cpp psort.cpp psort.hpp inputgen.hpp
	$(CXX) $(CXXFLAGS) bench.cpp psort.cpp -o bench

test: test_psort test_inputgen test_psort_asan bench_selftest gen
	./test_psort
	./test_psort_asan
	./test_inputgen
	@mkdir -p .selftest_data && ./gen uniform 1e6 --out .selftest_data > /dev/null
	@if ./bench_selftest --data .selftest_data --types uniform --sizes 1e6 --threads 1 --algos broken_test --runs 1 --out .selftest_data/r.csv > /dev/null 2>&1; \
	  then echo "SELFTEST FAILED: harness did not flag the deliberately broken sort"; exit 1; \
	  else echo "harness self-test ok (broken sort was caught)"; fi
	@rm -rf .selftest_data

test_psort: psort.cpp
	$(CXX) $(CXXFLAGS) -DTEST psort.cpp -o test_psort

# Sanitizer build with tiny cutoffs to force deep task/merge trees.
test_psort_asan: psort.cpp
	$(CXX) -O1 -g -std=c++17 -fopenmp -fsanitize=address,undefined -DTEST -DTASK_CUTOFF=64 -DMERGE_CUTOFF=40 psort.cpp -o test_psort_asan

test_inputgen: test_inputgen.cpp inputgen.hpp
	$(CXX) $(CXXFLAGS) test_inputgen.cpp -o test_inputgen

# Harness build with a deliberately wrong sort, which the harness must reject.
bench_selftest: bench.cpp psort.cpp psort.hpp inputgen.hpp
	$(CXX) $(CXXFLAGS) -DBENCH_SELFTEST bench.cpp psort.cpp -o bench_selftest

clean:
	rm -f gen bench test_psort test_psort_asan test_inputgen bench_selftest
	rm -rf .selftest_data

.PHONY: all test clean
