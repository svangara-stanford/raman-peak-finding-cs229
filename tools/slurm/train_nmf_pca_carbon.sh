#!/bin/bash
#
# SLURM batch script for training NMF/PCA model on Carbon region
# This fits the model using all spectra in the data directory

#SBATCH --job-name=nmf_train_carbon
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/nmf_train_carbon_%j.log
#SBATCH --error=logs/nmf_train_carbon_%j.log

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
        if [ -f "src/nmf_pca/fit.py" ]; then
            echo "✓ src/nmf_pca/fit.py exists"
        else
            echo "✗ src/nmf_pca/fit.py NOT FOUND"
        fi
    else
        echo "✗ src/nmf_pca/ directory NOT FOUND"
    fi
else
    echo "✗ src/ directory NOT FOUND"
fi
echo "Verifying Python can find module..."
python3 -c "import sys; sys.path.insert(0, '.'); import src.nmf_pca.fit; print('✓ Module import successful')" 2>&1 || echo "✗ Module import failed"
echo "Listing project directory (first 20):"
ls -1 | head -20
echo "Listing data directory files:"
ls -1 data | head -20
echo "=== END DEBUG INFO ==="

echo "Training NMF model for Carbon region (800-2000 cm⁻¹)"
echo "Processing ~102,600 spectra from 114 files (~848MB raw data)"
echo "Resampled to 1024 points per spectrum for Carbon region"

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 -m src.nmf_pca.fit \
  --region carbon \
  --data-dir data \
  --lower-clip 800 \
  --upper-clip 2000 \
  --input-len 1024 \
  --method nmf \
  --max-iter 400

echo "Training completed. Check models/nmf_pca/carbon/nmf/ for output files."

