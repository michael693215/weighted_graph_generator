#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------
# Linux (Gaming PC) Benchmark Runner
# Serial (--dijkstra, --dial) + OpenMP (--omp) only
# ---------------------------------------------------------

SMOKE=0

usage() {
    cat <<EOF
Usage: $0 [--smoke] [-h|--help]

Options:
  --smoke   Run a fast end-to-end validation pass on N=200 grids across all 3 sweeps.
  -h,--help Show this help message.

Environment overrides:
  SEEDS                Space-separated RNG seeds (default: "42"; e.g. SEEDS="42 43 44")
  DEFAULT_THREADS      OpenMP threads for Sweeps 1 & 3 (default: 6 for Ryzen 5 7500X3D 6C/12T)
  DEFAULT_DELTA        Default bucket width delta (default: 1000)
  SWEEP1_DELTAS        Space-separated delta values for Sweep 1 (default: "100 200 500 1000 1500 2000 3000 4000 5000")
  OVERSUB_PASSIVE_WAIT Set to 1 to use OMP_WAIT_POLICY=PASSIVE when threads > LOGICAL_CPUS (default: 1)
  MAX_W                Maximum cell weight (default: 100)
  K                    Graph parameter k (default: 0)
  OBS                  Obstacle density ratio (default: 0.25)
EOF
}

for arg in "$@"; do
    case "$arg" in
        --smoke) SMOKE=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $arg" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ ! -x "./driver" ]]; then
    echo "ERROR: ./driver not found or not executable. Build first with: make clean && make" >&2
    exit 1
fi

# ---------------------------------------------------------
# Standardized Benchmark Parameters
# ---------------------------------------------------------
MAX_W="${MAX_W:-100}"
K="${K:-0}"
OBS="${OBS:-0.25}"
SEEDS="${SEEDS:-42}"                 # Matches Mac & HPC seed (e.g. "42 43 44" for multi-seed)
DEFAULT_DELTA="${DEFAULT_DELTA:-1000}"

# Machine-specific defaults & OpenMP placement (Linux / libgomp)
DEFAULT_THREADS="${DEFAULT_THREADS:-6}"           # 6 physical cores on AMD Ryzen 5 7500X3D (6C/12T)
LOGICAL_CPUS="${LOGICAL_CPUS:-12}"
OVERSUB_PASSIVE_WAIT="${OVERSUB_PASSIVE_WAIT:-1}" # Set to 0 if default wait performs fine at t > 12

# OpenMP thread placement & affinity:
# 1,2,4,6 -> distinct physical cores; 8,10,12 -> all 6 cores populated before SMT siblings;
# 16,24,32,48,64 -> balanced oversubscription across all 6 cores
export OMP_PLACES=cores
export OMP_PROC_BIND=spread

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
if [[ "$SMOKE" -eq 1 ]]; then
    OUTFILE="bench_results_gamingpc_smoke_${TIMESTAMP}.txt"
    SWEEP1_N=200
    SWEEP1_DELTAS="100 1000"
    SWEEP2_NS="200"
    SWEEP2_THREADS="1 4 8"
    SWEEP3_NS="200"
else
    OUTFILE="bench_results_gamingpc_${TIMESTAMP}.txt"
    SWEEP1_N=10000
    SWEEP1_DELTAS="${SWEEP1_DELTAS:-100 200 500 1000 1500 2000 3000 4000 5000}"
    SWEEP2_NS="10000 20000"
    SWEEP2_THREADS="1 2 4 6 8 10 12 16 24 32 48 64"
    SWEEP3_NS="1000 2000 5000 10000 20000"
fi

# ---------------------------------------------------------
# Log Machine & Runtime Metadata
# ---------------------------------------------------------
COMPILER_VER="$(g++ --version 2>/dev/null | awk 'NR==1{print; exit}' || echo unknown)"

{
    echo "=========================================="
    echo "Mode             : $( [[ "$SMOKE" -eq 1 ]] && echo "SMOKE" || echo "FULL" )"
    echo "Host             : $(hostname)"
    echo "Date             : $(date)"
    echo "Kernel           : $(uname -r)"
    echo "Compiler         : ${COMPILER_VER}"
    echo "CPUs             : $(nproc)"
    echo "--- lscpu ---"
    lscpu | grep -E "Model name|Socket|Core|Thread|L1|L2|L3|NUMA" || true
    echo "--- free -h ---"
    free -h
    echo "--- OpenMP Environment ---"
    env | grep '^OMP_' | sort || true
    echo "OVERSUB_PASSIVE_WAIT=${OVERSUB_PASSIVE_WAIT} (applied when threads > ${LOGICAL_CPUS})"
    echo "--- Benchmark Config ---"
    echo "MAX_W=${MAX_W} K=${K} OBS=${OBS} SEEDS=\"${SEEDS}\" DEFAULT_DELTA=${DEFAULT_DELTA} DEFAULT_THREADS=${DEFAULT_THREADS}"
    echo "SWEEP1_N=${SWEEP1_N} SWEEP1_DELTAS=\"${SWEEP1_DELTAS}\""
    echo "SWEEP2_NS=\"${SWEEP2_NS}\" SWEEP2_THREADS=\"${SWEEP2_THREADS}\""
    echo "SWEEP3_NS=\"${SWEEP3_NS}\""
    echo "=========================================="
    echo ""
} > "$OUTFILE"

run_cmd() {
    echo "[$(date '+%H:%M:%S')] $*"
    echo ">>> CMD: $*" >> "$OUTFILE"
    "$@" >> "$OUTFILE" 2>&1
    echo "" >> "$OUTFILE"
}

# ---------------------------------------------------------
# SWEEP 1: Delta Sensitivity (Fixed N=10000, DEFAULT_THREADS)
# Positional args: <n> <w_max> <k> <obstacle_d> <seed>
# ---------------------------------------------------------
echo "########## SWEEP 1: DELTA SENSITIVITY ##########" >> "$OUTFILE"
for s in $SEEDS; do
    for d in $SWEEP1_DELTAS; do
        run_cmd ./driver "$SWEEP1_N" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$d" --threads="$DEFAULT_THREADS"
    done
done

# ---------------------------------------------------------
# SWEEP 2: Thread Scaling (N=10000 and N=20000, delta=1000)
# ---------------------------------------------------------
echo "########## SWEEP 2: THREAD SCALING ##########" >> "$OUTFILE"
for n in $SWEEP2_NS; do
    for s in $SEEDS; do
        for t in $SWEEP2_THREADS; do
            if (( t > LOGICAL_CPUS && OVERSUB_PASSIVE_WAIT == 1 )); then
                run_cmd env OMP_WAIT_POLICY=PASSIVE ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$DEFAULT_DELTA" --threads="$t"
            else
                run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$DEFAULT_DELTA" --threads="$t"
            fi
        done
    done
done

# ---------------------------------------------------------
# SWEEP 3: Algorithm & Grid Size Scaling (Dijkstra vs Dial vs OpenMP)
# ---------------------------------------------------------
echo "########## SWEEP 3: ALGORITHM & SIZE SCALING ##########" >> "$OUTFILE"
for n in $SWEEP3_NS; do
    for s in $SEEDS; do
        run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --dijkstra
        run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --dial
        run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$DEFAULT_DELTA" --threads="$DEFAULT_THREADS"
    done
done

echo "Done! Results saved to $OUTFILE"