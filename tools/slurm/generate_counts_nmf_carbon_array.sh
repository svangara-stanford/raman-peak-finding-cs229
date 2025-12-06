#!/bin/bash
#
# SLURM batch script for generating NMF counts for Carbon region using array jobs
# Processes one file per array task for parallelization
# Array task ID corresponds to file number (0.txt, 1.txt, etc.)

#SBATCH --job-name=nmf_counts_carbon
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/nmf_counts_carbon_%A_%a.log
#SBATCH --error=logs/nmf_counts_carbon_%A_%a.log
#SBATCH --array=0-113

module load python/3.12.1

cd ~/research/raman-peak-finding

# Set PYTHONPATH to include project root so src module can be found
export PYTHONPATH="${PWD}:${PYTHONPATH}"

mkdir -p logs

echo "=== DEBUG INFO ==="
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "Array task ID: ${SLURM_ARRAY_TASK_ID}"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "=== END DEBUG INFO ==="

txtfile="${SLURM_ARRAY_TASK_ID}.txt"

echo "Processing filename: ${txtfile} for Carbon region (800-2000 cm⁻¹)"

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 tools/generate_counts_nmf.py \
  --region carbon \
  --method nmf \
  "${txtfile}"

echo "Completed processing ${txtfile}. Output saved to counts/nmf/carbon/${txtfile%.txt}.csv"

