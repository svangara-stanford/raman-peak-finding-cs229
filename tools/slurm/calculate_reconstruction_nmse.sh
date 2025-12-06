#!/bin/bash
#
# SLURM batch script for calculating reconstruction NMSE for all methods and regions
# This processes all timesteps and all x,y coordinates for 3 methods (bayesian, em, nmf)
# and 2 regions (a1g, carbon), so it may take several hours
#
# NOTE: For faster parallel processing, use the array job version instead:
#   sbatch tools/slurm/calculate_reconstruction_nmse_array.sh
#   sbatch tools/slurm/aggregate_nmse_recon.sh

#SBATCH --job-name=nmse_recon
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/nmse_recon_%j.log
#SBATCH --error=logs/nmse_recon_%j.log
#SBATCH --partition=normal

module load python/3.12.1

cd ~/research/raman-peak-finding

# Set PYTHONPATH to include project root so src module can be found
export PYTHONPATH="${PWD}:${PYTHONPATH}"

mkdir -p logs
mkdir -p output/evals/nmse_recon

echo "=== JOB INFO ==="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Hostname: $(hostname)"
echo "Working directory: $(pwd)"
echo "Python version: $(python3 --version)"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "Start time: $(date)"
echo "=== END JOB INFO ==="

echo ""
echo "Starting reconstruction NMSE calculation..."
echo "This will process:"
echo "  - 3 methods: bayesian, em, nmf"
echo "  - 2 regions: a1g, carbon"
echo "  - All timesteps and all x,y coordinates"
echo ""

# Run the calculation
python3 tools/calculate_reconstruction_nmse.py \
  --data-dir data \
  --counts-dir counts \
  --output-dir output/evals/nmse_recon

EXIT_CODE=$?

echo ""
echo "=== JOB COMPLETION ==="
echo "End time: $(date)"
if [ $EXIT_CODE -eq 0 ]; then
    echo "Job completed successfully!"
    echo "Results saved to: output/evals/nmse_recon/"
    echo "  - nmse_by_region.csv"
    echo "  - nmse_by_peak.csv"
    echo "  - nmse_by_method.csv"
else
    echo "Job failed with exit code: ${EXIT_CODE}"
fi
echo "=== END JOB COMPLETION ==="

exit $EXIT_CODE

