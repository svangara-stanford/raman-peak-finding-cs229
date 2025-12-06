#!/bin/bash
#
# SLURM batch script for generating EM mixture model counts for Carbon region
# Processes all .txt files in data/ directory

#SBATCH --job-name=em_counts_carbon
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/em_counts_carbon_%j.log
#SBATCH --error=logs/em_counts_carbon_%j.log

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
echo "Checking directory structure..."
if [ -d "src" ]; then
    echo "✓ src/ directory exists"
    if [ -d "src/em_mixture_model" ]; then
        echo "✓ src/em_mixture_model/ directory exists"
        if [ -f "src/em_mixture_model/detect.py" ]; then
            echo "✓ src/em_mixture_model/detect.py exists"
        else
            echo "✗ src/em_mixture_model/detect.py NOT FOUND"
        fi
    else
        echo "✗ src/em_mixture_model/ directory NOT FOUND"
    fi
else
    echo "✗ src/ directory NOT FOUND"
fi
echo "Verifying Python can find module..."
python3 -c "import sys; sys.path.insert(0, '.'); import src.em_mixture_model.detect; print('✓ Module import successful')" 2>&1 || echo "✗ Module import failed"
echo "=== END DEBUG INFO ==="

echo "Generating EM mixture model counts for Carbon region (800-2000 cm⁻¹)"
echo "Processing all .txt files in data/ directory"
echo "Output will be saved to counts/em/carbon/"

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 tools/generate_counts_em.py \
  --region carbon \
  --shape lorentzian

echo "Counts generation completed. Check counts/em/carbon/ for output CSV files."

