#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------
# macOS (Apple Silicon) Full Cross-Product Benchmark Runner
# Serial (--dijkstra, --dial) + OpenMP (--omp)
# Full grid: N x Deltas x Threads (1..10)
# ---------------------------------------------------------

SMOKE=0
FORCE=0

usage() {
    cat <<EOF
Usage: $0 [--smoke] [--force] [-h|--help]

Options:
  --smoke   Run a fast end-to-end validation pass on N=200 grids across Deltas & Threads.
  --force   Continue even if macOS Low Power Mode is enabled.
  -h,--help Show this help message.

Environment overrides:
  GRID_NS         Space-separated grid sizes N (default: "100 500 1000 2000 5000 10000 20000")
  DELTAS          Space-separated delta values (default: "0 10 50 100 200 500 1000 1500 2000 3000 4000 5000")
  THREADS         Space-separated OpenMP thread counts (default: "1 2 3 4 5 6 7 8 9 10")
  RUNS            Trials per configuration (default: 1; set to 5 for median-of-5)
  SEEDS           Space-separated RNG seeds (default: "42")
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
SEEDS="${SEEDS:-42}"
RUNS="${RUNS:-1}"
COOLDOWN_SEC="${COOLDOWN_SEC:-5}"

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
if [[ "$SMOKE" -eq 1 ]]; then
    OUTFILE="bench_results_mac_smoke_${TIMESTAMP}.txt"
    GRID_NS="200"
    DELTAS="0 100 1000"
    THREADS="1 4 10"
else
    OUTFILE="bench_results_mac_${TIMESTAMP}.txt"
    GRID_NS="${GRID_NS:-100 500 1000 2000 5000 10000 20000}"
    DELTAS="${DELTAS:-0 10 50 100 200 500 1000 1500 2000 3000 4000 5000}"
    THREADS="${THREADS:-1 2 3 4 5 6 7 8 9 10}"
fi

# Compute total scheduled runs for live progress tracking
read -ra N_ARR <<< "$GRID_NS"
read -ra D_ARR <<< "$DELTAS"
read -ra T_ARR <<< "$THREADS"
read -ra S_ARR <<< "$SEEDS"
TOTAL_RUNS=$(( ${#N_ARR[@]} * ${#S_ARR[@]} * RUNS * (2 + ${#D_ARR[@]} * ${#T_ARR[@]}) ))
CUR_RUN=0

# ---------------------------------------------------------
# Log macOS Hardware, Power, and Thermal Metadata
# ---------------------------------------------------------
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_HUMAN="$(awk -v b="$MEM_BYTES" 'BEGIN { printf "%.2f GB (%s bytes)", b / (1024*1024*1024), b }')"

{
    echo "=========================================="
    echo "Mode             : $( [[ "$SMOKE" -eq 1 ]] && echo "SMOKE" || echo "FULL_CROSS_PRODUCT" )"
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
    echo "MAX_W=${MAX_W} K=${K} OBS=${OBS} SEEDS="${SEEDS}" RUNS=${RUNS} COOLDOWN_SEC=${COOLDOWN_SEC}"
    echo "GRID_NS="${GRID_NS}""
    echo "DELTAS="${DELTAS}""
    echo "THREADS="${THREADS}""
    echo "TOTAL_SCHEDULED_RUNS=${TOTAL_RUNS}"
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
    CUR_RUN=$((CUR_RUN + 1))
    echo "[${CUR_RUN}/${TOTAL_RUNS}] [$(date '+%H:%M:%S')] $*"
    echo ">>> CMD: $*" >> "$OUTFILE"
    "$@" >> "$OUTFILE" 2>&1
    echo "" >> "$OUTFILE"
    if [[ "$SMOKE" -eq 0 && "$COOLDOWN_SEC" -gt 0 && "$n_val" =~ ^[0-9]+$ && "$n_val" -ge 5000 ]]; then
        sleep "$COOLDOWN_SEC"
    fi
}

# ---------------------------------------------------------
# FULL SWEEP: Serial Baselines + (Delta x Threads) per Grid N
# Positional args: <n> <w_max> <k> <obstacle_d> <seed>
# ---------------------------------------------------------
for n in $GRID_NS; do
    echo "########## GRID SIZE N=${n} (${n} x ${n}) ##########" >> "$OUTFILE"
    for s in $SEEDS; do
        for ((r=1; r<=RUNS; r++)); do
            run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --dijkstra
            run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --dial
            for d in $DELTAS; do
                for t in $THREADS; do
                    run_cmd ./driver "$n" "$MAX_W" "$K" "$OBS" "$s" --omp --delta="$d" --threads="$t"
                done
            done
        done
    done
    log_therm "after N=${n}"
done

# ---------------------------------------------------------
# Append Verbose Summary Tables for LaTeX Generation
# ---------------------------------------------------------
echo "Generating verbose summary tables..."
python3 - "$OUTFILE" <<'PYEOF'

import re
import sys
import statistics
from collections import defaultdict

out_file = sys.argv[1]
with open(out_file, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()

unit_to_ms = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}

def fmt_ms(ms):
    if ms is None:
        return "N/A"
    if ms < 0.001:
        return f"{ms * 1e6:.1f} ns"
    if ms < 1.0:
        return f"{ms * 1e3:.2f} us"
    if ms < 1000.0:
        return f"{ms:.2f} ms"
    return f"{ms / 1000.0:.3f} s"

def fmt_speedup(base_ms, target_ms):
    if base_ms is None or target_ms is None or target_ms <= 0:
        return "N/A"
    return f"{base_ms / target_ms:.2f}x"

blocks = text.split(">>> CMD: ")
records = []

for blk in blocks[1:]:
    lines = blk.splitlines()
    if not lines:
        continue
    cmd_line = lines[0].strip()
    body = "\n".join(lines[1:])

    m_cmd = re.search(r"\./driver\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+(\d+)(.*)", cmd_line)
    if not m_cmd:
        continue
    n_cli = int(m_cmd.group(1))
    w_max_cli = int(m_cmd.group(2))
    k_cli = int(m_cmd.group(3))
    obs_cli = float(m_cmd.group(4))
    seed_cli = int(m_cmd.group(5))
    flags_str = m_cmd.group(6)

    delta_req = None
    m_dreq = re.search(r"--delta=(\d+)", flags_str)
    if m_dreq:
        delta_req = int(m_dreq.group(1))

    m_algo = re.search(r"Algorithm\s*:\s*(.+)", body)
    m_work = re.search(r"Workers\s*:\s*(\d+)", body)
    m_dused = re.search(r"Delta \(bucket\)\s*:\s*(\d+)", body)
    m_grid = re.search(r"Grid size\s*:\s*(\d+)\s*x\s*(\d+)\s*\((\d+)\s*cells\)", body)
    m_targ = re.search(r"Target cell\s*:\s*(\d+)\s*\(row\s*(\d+),\s*col\s*(\d+)\)", body)
    m_obs = re.search(r"Obstacle ratio\s*:\s*([0-9.]+)", body)
    m_reach = re.search(r"Reachable cells\s*:\s*(\d+)\s*/\s*(\d+)", body)
    m_bkt = re.search(r"Bucket steps\s*:\s*(\d+)\s*\(light phases:\s*(\d+)\)", body)
    m_dur = re.search(r"Duration\s*:\s*([0-9.]+)\s*(ns|us|ms|s)", body)
    m_rss = re.search(r"Peak RSS\s*:\s*([0-9.]+)\s*MB", body)
    m_cpu = re.search(r"CPU Load\s*:\s*([0-9.]+)\s*eff\.\s*cores\s*\(([0-9.]+)%\s*of\s*(\d+)\)", body)
    m_ver = re.search(r"Verification\s*:\s*(PASS|FAIL)", body)

    if not (m_algo and m_grid and m_dur and m_rss):
        continue

    algo = m_algo.group(1).strip()
    workers = int(m_work.group(1)) if m_work else 1
    delta_used = int(m_dused.group(1)) if m_dused else None
    n_val = int(m_grid.group(1))
    total_cells = int(m_grid.group(3))
    target_idx = int(m_targ.group(1)) if m_targ else -1
    target_rc = f"({m_targ.group(2)},{m_targ.group(3)})" if m_targ else "N/A"
    obs_val = float(m_obs.group(1)) if m_obs else obs_cli
    reach_cells = int(m_reach.group(1)) if m_reach else 0
    reach_pct = (100.0 * reach_cells / total_cells) if total_cells > 0 else 0.0
    bucket_steps = int(m_bkt.group(1)) if m_bkt else None
    light_phases = int(m_bkt.group(2)) if m_bkt else None
    dur_raw = f"{m_dur.group(1)} {m_dur.group(2)}"
    dur_ms = float(m_dur.group(1)) * unit_to_ms[m_dur.group(2)]
    rss_mb = float(m_rss.group(1))
    bytes_per_cell = (rss_mb * 1024.0 * 1024.0) / total_cells if total_cells > 0 else 0.0
    eff_cores = float(m_cpu.group(1)) if m_cpu else None
    cpu_eff_pct = float(m_cpu.group(2)) if m_cpu else None
    verified = m_ver.group(1) if m_ver else "SKIP"

    records.append({
        "n": n_val,
        "total_cells": total_cells,
        "seed": seed_cli,
        "w_max": w_max_cli,
        "k": k_cli,
        "obs": obs_val,
        "target_idx": target_idx,
        "target_rc": target_rc,
        "algo": algo,
        "delta_req": delta_req,
        "delta_used": delta_used,
        "threads": workers,
        "reach_cells": reach_cells,
        "reach_pct": reach_pct,
        "bucket_steps": bucket_steps,
        "light_phases": light_phases,
        "dur_raw": dur_raw,
        "dur_ms": dur_ms,
        "rss_mb": rss_mb,
        "bytes_per_cell": bytes_per_cell,
        "eff_cores": eff_cores,
        "cpu_eff_pct": cpu_eff_pct,
        "verified": verified,
    })

if not records:
    print("No benchmark records parsed.")
    sys.exit(0)

grouped = defaultdict(list)
for r in records:
    key = (r["n"], r["seed"], r["algo"], r["delta_req"], r["threads"])
    grouped[key].append(r)

agg = []
for key, grp in grouped.items():
    first = grp[0]
    med_ms = statistics.median(x["dur_ms"] for x in grp)
    med_rss = statistics.median(x["rss_mb"] for x in grp)
    eff_list = [x["eff_cores"] for x in grp if x["eff_cores"] is not None]
    pct_list = [x["cpu_eff_pct"] for x in grp if x["cpu_eff_pct"] is not None]
    bkt_list = [x["bucket_steps"] for x in grp if x["bucket_steps"] is not None]
    phs_list = [x["light_phases"] for x in grp if x["light_phases"] is not None]
    all_pass = all(x["verified"] == "PASS" for x in grp)
    ver_str = "PASS" if all_pass else ("SKIP" if all(x["verified"] == "SKIP" for x in grp) else "FAIL")

    item = dict(first)
    item["trials"] = len(grp)
    item["dur_ms"] = med_ms
    item["dur_fmt"] = fmt_ms(med_ms)
    item["rss_mb"] = med_rss
    item["bytes_per_cell"] = (med_rss * 1024.0 * 1024.0) / first["total_cells"]
    item["eff_cores"] = statistics.median(eff_list) if eff_list else None
    item["cpu_eff_pct"] = statistics.median(pct_list) if pct_list else None
    item["bucket_steps"] = int(round(statistics.median(bkt_list))) if bkt_list else None
    item["light_phases"] = int(round(statistics.median(phs_list))) if phs_list else None
    item["verified"] = ver_str
    agg.append(item)

dijkstra_map = {}
dial_map = {}
omp_1t_map = {}

for r in agg:
    if r["algo"] == "Serial Dijkstra":
        dijkstra_map[(r["n"], r["seed"])] = r
    elif r["algo"] == "Serial Dial":
        dial_map[(r["n"], r["seed"])] = r
    elif r["algo"] == "OpenMP Delta-Stepping" and r["threads"] == 1:
        omp_1t_map[(r["n"], r["seed"], r["delta_req"])] = r

all_ns = sorted(set(r["n"] for r in agg))
all_seeds = sorted(set(r["seed"] for r in agg))
all_deltas = sorted(set(r["delta_req"] for r in agg if r["delta_req"] is not None))
all_threads = sorted(set(r["threads"] for r in agg if r["algo"] == "OpenMP Delta-Stepping"))

lines = []
lines.append("=" * 150)
lines.append("VERBOSE BENCHMARK SUMMARY REPORT (READY FOR LATEX CONVERSION)")
lines.append(f"Total Parsed Runs: {len(records)} | Unique Configurations: {len(agg)} | Trials/Config: {max(r['trials'] for r in agg)}")
lines.append(f"Grid Sizes (N)   : {all_ns}")
lines.append(f"Seeds            : {all_seeds}")
lines.append(f"Delta Values     : {all_deltas}  (Note: delta_req=0 means driver auto-selected delta_used)")
lines.append(f"Thread Counts    : {all_threads}")
lines.append("=" * 150)
lines.append("")

# SECTION 1: SERIAL BASELINES TABLE (DIJKSTRA VS DIAL)
lines.append("### SECTION 1: SERIAL BASELINES (DIJKSTRA VS. DIAL) ###")
hdr1 = (
    f"{'Grid (N x N)':<15} | {'Seed':<4} | {'Total Cells':<11} | {'Reachable':<11} | "
    f"{'Dijkstra Time':<13} | {'Dijk ms':<10} | {'Dijk RSS':<10} | {'Dijk Cores':<10} | "
    f"{'Dial Time':<13} | {'Dial ms':<10} | {'Dial RSS':<10} | {'Dial Cores':<10} | "
    f"{'Dial/Dijk':<9} | {'Verified':<8}"
)
lines.append(hdr1)
lines.append("-" * len(hdr1))

for n in all_ns:
    for s in all_seeds:
        dj = dijkstra_map.get((n, s))
        dl = dial_map.get((n, s))
        if not dj and not dl:
            continue
        ref = dj or dl
        grid_lbl = f"{n:,} x {n:,}"
        dj_t = dj["dur_fmt"] if dj else "N/A"
        dj_ms = f"{dj['dur_ms']:.3f}" if dj else "N/A"
        dj_rss = f"{dj['rss_mb']:.2f} MB" if dj else "N/A"
        dj_c = f"{dj['eff_cores']:.2f}" if (dj and dj["eff_cores"] is not None) else "N/A"

        dl_t = dl["dur_fmt"] if dl else "N/A"
        dl_ms = f"{dl['dur_ms']:.3f}" if dl else "N/A"
        dl_rss = f"{dl['rss_mb']:.2f} MB" if dl else "N/A"
        dl_c = f"{dl['eff_cores']:.2f}" if (dl and dl["eff_cores"] is not None) else "N/A"

        spd = fmt_speedup(dj["dur_ms"] if dj else None, dl["dur_ms"] if dl else None)
        ver = f"{dj['verified'] if dj else '-'}/{dl['verified'] if dl else '-'}"
        lines.append(
            f"{grid_lbl:<15} | {s:<4} | {ref['total_cells']:<11,} | {ref['reach_cells']:<11,} | "
            f"{dj_t:<13} | {dj_ms:<10} | {dj_rss:<10} | {dj_c:<10} | "
            f"{dl_t:<13} | {dl_ms:<10} | {dl_rss:<10} | {dl_c:<10} | "
            f"{spd:<9} | {ver:<8}"
        )
lines.append("")

# SECTION 2: BEST OPENMP CONFIGURATION PER GRID SIZE N
lines.append("### SECTION 2: OPTIMAL OPENMP DELTA-STEPPING CONFIG PER GRID SIZE ###")
hdr2 = (
    f"{'Grid (N x N)':<15} | {'Seed':<4} | {'Best Delta (req->used)':<22} | {'Best Threads':<12} | "
    f"{'OMP Time':<12} | {'OMP ms':<10} | {'Steps':<7} | {'Phases':<8} | "
    f"{'Peak RSS':<10} | {'Eff Cores (Eff%)':<18} | {'vs Dijk':<8} | {'vs Dial':<8} | {'vs 1T-OMP':<9}"
)
lines.append(hdr2)
lines.append("-" * len(hdr2))

for n in all_ns:
    for s in all_seeds:
        omp_runs = [r for r in agg if r["algo"] == "OpenMP Delta-Stepping" and r["n"] == n and r["seed"] == s]
        if not omp_runs:
            continue
        best = min(omp_runs, key=lambda x: x["dur_ms"])
        dj = dijkstra_map.get((n, s))
        dl = dial_map.get((n, s))
        o1 = omp_1t_map.get((n, s, best["delta_req"]))
        grid_lbl = f"{n:,} x {n:,}"
        d_str = f"{best['delta_req']} -> {best['delta_used']}"
        rss_str = f"{best['rss_mb']:.2f} MB"
        ec_str = f"{best['eff_cores']:.2f} ({best['cpu_eff_pct']:.1f}%)" if best["eff_cores"] is not None else "N/A"
        lines.append(
            f"{grid_lbl:<15} | {s:<4} | {d_str:<22} | {best['threads']:<12} | "
            f"{best['dur_fmt']:<12} | {best['dur_ms']:<10.3f} | {str(best['bucket_steps']):<7} | {str(best['light_phases']):<8} | "
            f"{rss_str:<10} | {ec_str:<18} | "
            f"{fmt_speedup(dj['dur_ms'] if dj else None, best['dur_ms']):<8} | "
            f"{fmt_speedup(dl['dur_ms'] if dl else None, best['dur_ms']):<8} | "
            f"{fmt_speedup(o1['dur_ms'] if o1 else None, best['dur_ms']):<9}"
        )
lines.append("")

# SECTION 3: 2D MATRICES PER GRID SIZE (DELTA x THREADS)
lines.append("### SECTION 3: 2D MATRICES PER GRID SIZE (DELTA x THREADS) ###")
for n in all_ns:
    for s in all_seeds:
        omp_runs = [r for r in agg if r["algo"] == "OpenMP Delta-Stepping" and r["n"] == n and r["seed"] == s]
        if not omp_runs:
            continue
        dj = dijkstra_map.get((n, s))
        dl = dial_map.get((n, s))
        ref = omp_runs[0]
        lookup = {(r["delta_req"], r["threads"]): r for r in omp_runs}

        dj_desc = f"{dj['dur_fmt']} ({dj['rss_mb']:.2f} MB)" if dj else "N/A"
        dl_desc = f"{dl['dur_fmt']} ({dl['rss_mb']:.2f} MB)" if dl else "N/A"

        lines.append("=" * 140)
        lines.append(
            f"GRID N = {n:,} x {n:,} ({ref['total_cells']:,} cells, {ref['reach_cells']:,} reachable [{ref['reach_pct']:.2f}%], seed={s}) | "
            f"Baselines -> Dijkstra: {dj_desc}, Dial: {dl_desc}"
        )
        lines.append("-" * 140)

        t_cols = " | ".join(f"{'T=' + str(t):<11}" for t in all_threads)
        lines.append(f"[Runtime] {'Delta (req->used)':<18} | {'Steps':<6} | {'Phases':<7} | {t_cols}")
        for d in all_deltas:
            sample = next((lookup[(d, t)] for t in all_threads if (d, t) in lookup), None)
            d_lbl = f"{d}->{sample['delta_used']}" if sample else str(d)
            st_lbl = str(sample["bucket_steps"]) if sample else "-"
            ph_lbl = str(sample["light_phases"]) if sample else "-"
            row_vals = []
            for t in all_threads:
                item = lookup.get((d, t))
                row_vals.append(f"{item['dur_fmt'] if item else 'N/A':<11}")
            lines.append(f"          {d_lbl:<18} | {st_lbl:<6} | {ph_lbl:<7} | " + " | ".join(row_vals))
        lines.append("")

        lines.append(f"[Speedup vs Dial] {'Delta':<18} | " + " | ".join(f"{'T=' + str(t):<11}" for t in all_threads))
        for d in all_deltas:
            row_vals = []
            for t in all_threads:
                item = lookup.get((d, t))
                spd = fmt_speedup(dl["dur_ms"] if dl else None, item["dur_ms"] if item else None)
                row_vals.append(f"{spd:<11}")
            lines.append(f"                  {str(d):<18} | " + " | ".join(row_vals))
        lines.append("")

        lines.append(f"[Eff. Cores (CPU%)] {'Delta':<18} | " + " | ".join(f"{'T=' + str(t):<13}" for t in all_threads))
        for d in all_deltas:
            row_vals = []
            for t in all_threads:
                item = lookup.get((d, t))
                if item and item["eff_cores"] is not None:
                    cell = f"{item['eff_cores']:.2f}({item['cpu_eff_pct']:.0f}%)"
                else:
                    cell = "N/A"
                row_vals.append(f"{cell:<13}")
            lines.append(f"                    {str(d):<18} | " + " | ".join(row_vals))
        lines.append("")

        lines.append(f"[Peak RSS (MB)] {'Delta':<18} | " + " | ".join(f"{'T=' + str(t):<11}" for t in all_threads))
        for d in all_deltas:
            row_vals = []
            for t in all_threads:
                item = lookup.get((d, t))
                cell = f"{item['rss_mb']:.2f}" if item else "N/A"
                row_vals.append(f"{cell:<11}")
            lines.append(f"                {str(d):<18} | " + " | ".join(row_vals))
        lines.append("")

# SECTION 4: COMPLETE MASTER FLAT TABLE (EVERY RUN / CONFIG)
lines.append("### SECTION 4: COMPLETE MASTER FLAT TABLE (ALL CONFIGURATIONS & METRICS) ###")
hdr4 = (
    f"{'N':<6} | {'TotalCells':<10} | {'Seed':<4} | {'Algorithm':<21} | {'DeltaReq':<8} | {'DeltaUsed':<9} | "
    f"{'Threads':<7} | {'Reachable':<10} | {'Reach%':<6} | {'Steps':<6} | {'Phases':<7} | {'Phs/Stp':<7} | "
    f"{'Duration':<11} | {'Dur_ms':<11} | {'Dur_s':<9} | {'vsDijk':<7} | {'vsDial':<7} | {'vs1TOMP':<7} | "
    f"{'RSS_MB':<9} | {'B/Cell':<6} | {'EffCores':<8} | {'CPUEff%':<7} | {'Ver':<4}"
)
lines.append(hdr4)
lines.append("-" * len(hdr4))

algo_order = {"Serial Dijkstra": 0, "Serial Dial": 1, "OpenMP Delta-Stepping": 2}
sorted_agg = sorted(
    agg,
    key=lambda x: (
        x["n"],
        x["seed"],
        algo_order.get(x["algo"], 9),
        x["delta_req"] if x["delta_req"] is not None else -1,
        x["threads"],
    ),
)

for r in sorted_agg:
    dj = dijkstra_map.get((r["n"], r["seed"]))
    dl = dial_map.get((r["n"], r["seed"]))
    o1 = omp_1t_map.get((r["n"], r["seed"], r["delta_req"])) if r["algo"] == "OpenMP Delta-Stepping" else None

    d_req_s = str(r["delta_req"]) if r["delta_req"] is not None else "N/A"
    d_usd_s = str(r["delta_used"]) if r["delta_used"] is not None else "N/A"
    st_s = str(r["bucket_steps"]) if r["bucket_steps"] is not None else "N/A"
    ph_s = str(r["light_phases"]) if r["light_phases"] is not None else "N/A"
    pps_s = f"{(r['light_phases'] / r['bucket_steps']):.2f}" if (r["bucket_steps"] and r["light_phases"]) else "N/A"
    ec_s = f"{r['eff_cores']:.2f}" if r["eff_cores"] is not None else "N/A"
    ep_s = f"{r['cpu_eff_pct']:.2f}" if r["cpu_eff_pct"] is not None else "N/A"

    lines.append(
        f"{r['n']:<6} | {r['total_cells']:<10} | {r['seed']:<4} | {r['algo']:<21} | {d_req_s:<8} | {d_usd_s:<9} | "
        f"{r['threads']:<7} | {r['reach_cells']:<10} | {r['reach_pct']:<6.2f} | {st_s:<6} | {ph_s:<7} | {pps_s:<7} | "
        f"{r['dur_fmt']:<11} | {r['dur_ms']:<11.3f} | {(r['dur_ms']/1000.0):<9.4f} | "
        f"{fmt_speedup(dj['dur_ms'] if dj else None, r['dur_ms']):<7} | "
        f"{fmt_speedup(dl['dur_ms'] if dl else None, r['dur_ms']):<7} | "
        f"{fmt_speedup(o1['dur_ms'] if o1 else None, r['dur_ms']):<7} | "
        f"{r['rss_mb']:<9.2f} | {r['bytes_per_cell']:<6.2f} | {ec_s:<8} | {ep_s:<7} | {r['verified']:<4}"
    )

lines.append("")
lines.append("=" * 150)
lines.append("END OF VERBOSE SUMMARY REPORT")
lines.append("=" * 150)

summary_text = "\n".join(lines) + "\n"
with open(out_file, "a", encoding="utf-8") as f:
    f.write("\n" + summary_text)

print(summary_text)

PYEOF

echo "Done! Full raw logs + verbose summary tables saved to $OUTFILE"
