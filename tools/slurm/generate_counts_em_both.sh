#!/bin/bash
#
# SLURM batch script for generating EM mixture model counts for both A1g and Carbon regions
# Uses array job to run both regions in parallel
# Array task 0 = A1g, task 1 = Carbon

#SBATCH --job-name=em_counts_both
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/em_counts_both_%A_%a.log
#SBATCH --error=logs/em_counts_both_%A_%a.log
#SBATCH --array=0-1

module load python/3.12.1

cd ~/research/raman-peak-finding

# Set PYTHONPATH to include project root so src module can be found
export PYTHONPATH="${PWD}:${PYTHONPATH}"

mkdir -p logs

echo "=== DEBUG INFO ==="
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "Array task ID: ${SLURM_ARRAY_TASK_ID}"
echo "=== END DEBUG INFO ==="

if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    REGION="a1g"
    LOWER=200
    UPPER=800
    echo "Generating EM mixture model counts for A1g region (200-800 cm⁻¹)"
elif [ "${SLURM_ARRAY_TASK_ID}" -eq 1 ]; then
    REGION="carbon"
    LOWER=800
    UPPER=2000
    echo "Generating EM mixture model counts for Carbon region (800-2000 cm⁻¹)"
else
    echo "Error: Invalid array task ID ${SLURM_ARRAY_TASK_ID}. Must be 0 or 1."
    exit 1
fi

echo "Processing all .txt files in data/ directory"
echo "Output will be saved to counts/em/${REGION}/"

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 tools/generate_counts_em.py \
  --region "${REGION}" \
  --shape lorentzian

echo "Counts generation completed for ${REGION}. Check counts/em/${REGION}/ for output CSV files."

