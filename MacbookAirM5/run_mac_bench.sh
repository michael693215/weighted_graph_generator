#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------
# macOS (Apple Silicon) Benchmark Runner
# Serial (--dijkstra, --dial) + OpenMP (--omp) only
# ---------------------------------------------------------

SMOKE=0
FORCE=0

usage() {
    cat <<EOF
Usage: $0 [--smoke] [--force] [-h|--help]

Options:
  --smoke   Run a fast end-to-end validation pass on N=200 grids across all 3 sweeps.
  --force   Continue even if macOS Low Power Mode is enabled.
  -h,--help Show this help message.

Environment overrides:
  SEEDS           Space-separated RNG seeds (default: "42"; e.g. SEEDS="42 43 44")
  DEFAULT_THREADS OpenMP threads for Sweeps 1 & 3 (default: 10 for M5 4P+6E)
  DEFAULT_DELTA   Default bucket width delta (default: 1000)
  SWEEP1_DELTAS   Space-separated delta values for Sweep 1 (default: "100 200 500 1000 1500 2000 3000 4000 5000")
  COOLDOWN_SEC    Seconds to pause after heavy runs (N >= 5000) for fanless thermal recovery (default: 5)
  MAX_W           Maximum cell weight (default: 100)
  K               Graph parameter k (default: 0)
  OBS             Obstacle density ratio (default: 0.25)
EOF
}

for arg in "$@"; do
    case "$arg" in
        --smoke) SMOKE=1 ;;
        --force) FORCE=1 ;;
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
# Pre-flight Power & Placement Checks (macOS-specific)
# ---------------------------------------------------------
LPM="$(pmset -g 2>/dev/null | awk '/lowpowermode/ {print $2; exit}' || true)"
if [[ -n "$LPM" && "$LPM" != "0" ]]; then
    if [[ "$FORCE" -eq 0 ]]; then
        echo "ERROR: macOS Low Power Mode is enabled (lowpowermode=${LPM})." >&2
        echo "Low Power Mode forces threads onto Efficiency cores and invalidates Super-core placement." >&2
        echo "Disable Low Power Mode in System Settings > Battery (or run: sudo pmset -a lowpowermode 0)," >&2
        echo "or re-run with --force to override." >&2
        exit 1
    else
        echo "WARNING: macOS Low Power Mode is enabled (lowpowermode=${LPM}); continuing due to --force." >&2
    fi
fi

BATT_INFO="$(pmset -g batt 2>/dev/null || true)"
if ! grep -q "AC Power" <<< "$BATT_INFO"; then
    echo "================================================================" >&2
    echo "WARNING: Running on BATTERY POWER instead of AC Power!" >&2
    echo "Connect AC power for consistent frequencies and repeatability." >&2
    echo "================================================================" >&2
fi

# ---------------------------------------------------------
# Standardized Benchmark Parameters
# ---------------------------------------------------------
MAX_W="${MAX_W:-100}"
K="${K:-0}"
OBS="${OBS:-0.25}"
SEEDS="${SEEDS:-42}"                 # Matches Gaming PC & HPC seed (e.g. "42 43 44" for multi-seed)
DEFAULT_DELTA="${DEFAULT_DELTA:-1000}"

# Machine-specific defaults
DEFAULT_THREADS="${DEFAULT_THREADS:-10}"  # 10 physical cores on Apple M5 (4 Super + 6 Efficiency)
COOLDOWN_SEC="${COOLDOWN_SEC:-5}"

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
if [[ "$SMOKE" -eq 1 ]]; then
    OUTFILE="bench_results_mac_smoke_${TIMESTAMP}.txt"
    SWEEP1_N=200
    SWEEP1_DELTAS="100 1000"
    SWEEP2_NS="200"
    SWEEP2_THREADS="1 4 8"
    SWEEP3_NS="200"
else
    OUTFILE="bench_results_mac_${TIMESTAMP}.txt"
    SWEEP1_N=10000
    SWEEP1_DELTAS="${SWEEP1_DELTAS:-100 200 500 1000 1500 2000 3000 4000 5000}"
    SWEEP2_NS="10000 20000"
    SWEEP2_THREADS="1 2 4 6 8 10 12 16 24 32 48 64"
    SWEEP3_NS="1000 2000 5000 10000 20000"
fi

# ---------------------------------------------------------
# Log macOS Hardware, Power, and Thermal Metadata
# ---------------------------------------------------------
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_HUMAN="$(awk -v b="$MEM_BYTES" 'BEGIN { printf "%.2f GB (%s bytes)", b / (1024*1024*1024), b }')"

{
    echo "=========================================="
    echo "Mode             : $( [[ "$SMOKE" -eq 1 ]] && echo "SMOKE" || echo "FULL" )"
    echo "Host             : $(hostname)"
    echo "Date             : $(date)"
    echo "Arch             : $(uname -m)"
    echo "--- OS Version ---"
    sw_vers
    echo "--- CPU & Memory ---"
    echo "CPU Brand        : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
    echo "Physical CPUs    : $(sysctl -n hw.physicalcpu 2>/dev/null || echo unknown)"
    echo "Logical CPUs     : $(sysctl -n hw.logicalcpu 2>/dev/null || echo unknown)"
    echo "Memory           : ${MEM_HUMAN}"
    echo "--- Perf Level 0 (Super / P-Cores) ---"
    sysctl hw.perflevel0 2>/dev/null || true
    echo "--- Perf Level 1 (Efficiency / E-Cores) ---"
    sysctl hw.perflevel1 2>/dev/null || true
    echo "--- Power & Thermal Baseline ---"
    echo "Low Power Mode   : ${LPM:-unknown}"
    echo "${BATT_INFO}"
    pmset -g therm 2>&1 || true
    echo "--- Benchmark Config ---"
    echo "MAX_W=${MAX_W} K=${K} OBS=${OBS} SEEDS=\"${SEEDS}\" DEFAULT_DELTA=${DEFAULT_DELTA} DEFAULT_THREADS=${DEFAULT_THREADS} COOLDOWN_SEC=${COOLDOWN_SEC}"
    echo "SWEEP1_N=${SWEEP1_N} SWEEP1_DELTAS=\"${SWEEP1_DELTAS}\""
    echo "SWEEP2_NS=\"${SWEEP2_NS}\" SWEEP2_THREADS=\"${SWEEP2_THREADS}\""
    echo "SWEEP3_NS=\"${SWEEP3_NS}\""
    echo "=========================================="
    echo ""
} > "$OUTFILE"

log_therm() {
    local label="$1"
    {
        echo "--- Thermal Status (${label}) ---"
        pmset -g therm 2>&1 || true
        echo ""
    } >> "$OUTFILE"
}

run_cmd() {
    local n_val="$2"
    echo "[$(date '+%H:%M:%S')] $*"
    echo ">>> CMD: $*" >> "$OUTFILE"
    "$@" >> "$OUTFILE" 2>&1
    echo "" >> "$OUTFILE"
    if [[ "$SMOKE" -eq 0 && "$COOLDOWN_SEC" -gt 0 && "$n_val" =~ ^[0-9]+$ && "$n_val" -ge 5000 ]]; then
        sleep "$COOLDOWN_SEC"
    fi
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
log_therm "after Sweep 1"

# ---------------------------------------------------------
# SWEEP 2: Thread Scaling (N=10000 and N=20000, delta=1000)
# ---------------------------------------------------------
echo "########## SWEEP 2: THREAD SCALING ##########" >> "$OUTFILE"
for n in $SWEEP2_NS; do
    for s in $SEEDS; do
        for t in $SWEEP2_THREADS; do
            run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$DEFAULT_DELTA" --threads="$t"
        done
    done
done
log_therm "after Sweep 2"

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
log_therm "after Sweep 3"

echo "Done! Results saved to $OUTFILE"