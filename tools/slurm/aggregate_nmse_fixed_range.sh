#!/bin/bash
#
# SLURM script to aggregate intermediate NMSE results from array jobs
# Run this after all array tasks from reconstruction_error_fixed_range_array.sh complete
#
# Usage: sbatch tools/slurm/aggregate_nmse_fixed_range.sh

#SBATCH --job-name=nmse_fixed_range_agg
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/nmse_fixed_range_aggregate_%j.log
#SBATCH --error=logs/nmse_fixed_range_aggregate_%j.log
#SBATCH --partition=normal

module load python/3.12.1

cd ~/research/raman-peak-finding

# Set PYTHONPATH to include project root so src module can be found
export PYTHONPATH="${PWD}:${PYTHONPATH}"

mkdir -p logs
mkdir -p output/evals/nmse_fixed_range

echo "=== JOB INFO ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "Start time: $(date)"
echo "=== END JOB INFO ==="

echo ""
echo "Aggregating intermediate NMSE results..."
echo "Looking for intermediate files in: output/evals/nmse_fixed_range/intermediate/"

# Count intermediate files
INTERMEDIATE_COUNT=$(ls -1 output/evals/nmse_fixed_range/intermediate/timestep_*.npz 2>/dev/null | wc -l)
echo "Found ${INTERMEDIATE_COUNT} intermediate files"

if [ ${INTERMEDIATE_COUNT} -eq 0 ]; then
    echo "ERROR: No intermediate files found!"
    echo "Make sure the array job completed successfully first."
    exit 1
fi

# Run the aggregation
python3 tools/reconstruction_error_fixed_range.py \
  --output-dir output/evals/nmse_fixed_range \
  --intermediate-dir output/evals/nmse_fixed_range/intermediate \
  --data-dir data \
  --aggregate-only

EXIT_CODE=$?

echo ""
echo "=== JOB COMPLETION ==="
echo "End time: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "Aggregation completed successfully!"
    echo "Final results saved to: output/evals/nmse_fixed_range/"
    echo "  - nmse_by_region.csv"
    echo "  - nmse_by_peak.csv"
    echo "  - nmse_by_method.csv"
else
    echo "Aggregation failed with exit code: ${EXIT_CODE}"
fi
echo "=== END JOB COMPLETION ==="

exit $EXIT_CODE



