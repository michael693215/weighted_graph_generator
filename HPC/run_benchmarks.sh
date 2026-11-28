#!/bin/bash
#SBATCH --job-name=flood_bench
#SBATCH --output=flood_bench_%j.out
#SBATCH --error=flood_bench_%j.err
#SBATCH --cluster=chip-cpu
#SBATCH --nodes=1
#SBATCH --nodelist=c21-14
#SBATCH --exclusive
#SBATCH --partition=support
#SBATCH --account=pi_doit
#SBATCH --qos=support
#SBATCH --time=02:00:00
#SBATCH --mem=64G

cd "$SLURM_SUBMIT_DIR"

OUTFILE="bench_results_${SLURM_JOB_ID}.txt"

# Common parameters
MAX_W=100
OBS=0.25
SEEDS="0"           # Change to "0 1 2" later for multi-seed medians
DEFAULT_DELTA=1000
DEFAULT_THREADS=16

# Log node metadata for the report
{
    echo "=========================================="
    echo "Job ID   : ${SLURM_JOB_ID}"
    echo "Host     : $(hostname)"
    echo "Date     : $(date)"
    echo "CPUs     : $(nproc)"
    lscpu | grep -E "Model name|Socket|Core|Thread|L3"
    echo "=========================================="
    echo ""
} > "$OUTFILE"

run_cmd() {
    echo ">>> CMD: $*" >> "$OUTFILE"
    "$@" >> "$OUTFILE" 2>&1
    echo "" >> "$OUTFILE"
}

# ---------------------------------------------------------
# SWEEP 1: Delta Sensitivity (Fixed N=10000, Threads=16)
# ---------------------------------------------------------
echo "########## SWEEP 1: DELTA SENSITIVITY ##########" >> "$OUTFILE"
for s in $SEEDS; do
    for d in 50 100 200 500 1000 2000 5000; do
        run_cmd ./driver 10000 $MAX_W $s $OBS --omp --delta=$d --threads=$DEFAULT_THREADS
    done
done

# ---------------------------------------------------------
# SWEEP 2: Thread Scaling (N=10000 and N=20000)
# ---------------------------------------------------------
echo "########## SWEEP 2: THREAD SCALING ##########" >> "$OUTFILE"
for n in 10000 20000; do
    for s in $SEEDS; do
        for t in 1 2 4 8 16 32; do
            run_cmd ./driver $n $MAX_W $s $OBS --omp --delta=$DEFAULT_DELTA --threads=$t
        done
    done
done

# ---------------------------------------------------------
# SWEEP 3: Grid Size Scaling (Dijkstra vs Dial vs OpenMP)
# ---------------------------------------------------------
echo "########## SWEEP 3: ALGORITHM & SIZE SCALING ##########" >> "$OUTFILE"
for n in 1000 2000 5000 10000 20000; do
    for s in $SEEDS; do
        # Standard Serial Dijkstra (verify flag matches your driver.cpp)
        run_cmd ./driver $n $MAX_W $s $OBS --dijkstra
        # Serial Dial's
        run_cmd ./driver $n $MAX_W $s $OBS --dial
        # OpenMP Delta-Stepping
        run_cmd ./driver $n $MAX_W $s $OBS --omp --delta=$DEFAULT_DELTA --threads=$DEFAULT_THREADS
    done
done

echo "Done! Results saved to $OUTFILE"
