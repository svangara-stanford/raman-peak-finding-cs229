#!/bin/bash
#
# SLURM array job script for calculating reconstruction NMSE
# Processes one timestep per array task for parallelization
# Array task ID corresponds to timestep number (0-113)
#
# After all array tasks complete, run the aggregation script:
#   sbatch tools/slurm/aggregate_nmse_recon.sh

#SBATCH --job-name=nmse_recon
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/nmse_recon_%A_%a.log
#SBATCH --error=logs/nmse_recon_%A_%a.log
#SBATCH --array=0-113
#SBATCH --partition=normal

module load python/3.12.1

cd ~/research/raman-peak-finding

# Set PYTHONPATH to include project root so src module can be found
export PYTHONPATH="${PWD}:${PYTHONPATH}"

mkdir -p logs
mkdir -p output/evals/nmse_recon/intermediate

TIMESTEP=${SLURM_ARRAY_TASK_ID}

echo "=== JOB INFO ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Processing timestep: ${TIMESTEP}"
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "Start time: $(date)"
echo "=== END JOB INFO ==="

echo ""
echo "Processing timestep ${TIMESTEP} for all methods and regions..."

# Run the calculation for this single timestep
python3 tools/calculate_reconstruction_nmse.py \
  --data-dir data \
  --counts-dir counts \
  --output-dir output/evals/nmse_recon \
  --intermediate-dir output/evals/nmse_recon/intermediate \
  --timestep ${TIMESTEP}

EXIT_CODE=$?

echo ""
echo "=== JOB COMPLETION ==="
echo "End time: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "Timestep ${TIMESTEP} processed successfully!"
    echo "Intermediate results saved to: output/evals/nmse_recon/intermediate/timestep_${TIMESTEP}.npz"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi
echo "=== END JOB COMPLETION ==="

exit $EXIT_CODE

