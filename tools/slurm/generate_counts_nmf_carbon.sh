#!/bin/bash
#
# SLURM batch script for generating NMF counts for Carbon region
# Processes all .txt files in data/ directory

#SBATCH --job-name=nmf_counts_carbon
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/nmf_counts_carbon_%j.log
#SBATCH --error=logs/nmf_counts_carbon_%j.log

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
    if [ -d "src/nmf_pca" ]; then
        echo "✓ src/nmf_pca/ directory exists"
        if [ -f "src/nmf_pca/detect.py" ]; then
            echo "✓ src/nmf_pca/detect.py exists"
        else
            echo "✗ src/nmf_pca/detect.py NOT FOUND"
        fi
    else
        echo "✗ src/nmf_pca/ directory NOT FOUND"
    fi
else
    echo "✗ src/ directory NOT FOUND"
fi
echo "Verifying Python can find module..."
python3 -c "import sys; sys.path.insert(0, '.'); import src.nmf_pca.detect; print('✓ Module import successful')" 2>&1 || echo "✗ Module import failed"
echo "Checking model files..."
if [ -f "models/nmf_pca/carbon/nmf/nmf_carbon.npz" ]; then
    echo "✓ Model file exists"
else
    echo "✗ Model file NOT FOUND: models/nmf_pca/carbon/nmf/nmf_carbon.npz"
fi
if [ -f "models/nmf_pca/carbon/nmf/mapping_nmf_carbon.json" ]; then
    echo "✓ Mapping file exists"
else
    echo "✗ Mapping file NOT FOUND: models/nmf_pca/carbon/nmf/mapping_nmf_carbon.json"
fi
echo "=== END DEBUG INFO ==="

echo "Generating NMF counts for Carbon region (800-2000 cm⁻¹)"
echo "Processing all .txt files in data/ directory"
echo "Output will be saved to counts/nmf/carbon/"

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 tools/generate_counts_nmf.py \
  --region carbon \
  --method nmf

echo "Counts generation completed. Check counts/nmf/carbon/ for output CSV files."

