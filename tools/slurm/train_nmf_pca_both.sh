#!/bin/bash
#
# SLURM batch script for training NMF/PCA models on both A1g and Carbon regions
# Uses array job to run both regions in parallel
# Array task 0 = A1g, task 1 = Carbon

#SBATCH --job-name=nmf_train_both
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/nmf_train_both_%A_%a.log
#SBATCH --error=logs/nmf_train_both_%A_%a.log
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
echo "=== END DEBUG INFO ==="

if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
    REGION="a1g"
    LOWER=200
    UPPER=800
    INPUT_LEN=768
    echo "Training NMF model for A1g region (200-800 cm⁻¹)"
    echo "Processing ~102,600 spectra, resampled to 768 points"
elif [ "${SLURM_ARRAY_TASK_ID}" -eq 1 ]; then
    REGION="carbon"
    LOWER=800
    UPPER=2000
    INPUT_LEN=1024
    echo "Training NMF model for Carbon region (800-2000 cm⁻¹)"
    echo "Processing ~102,600 spectra, resampled to 1024 points"
else
    echo "Error: Invalid array task ID ${SLURM_ARRAY_TASK_ID}. Must be 0 or 1."
    exit 1
fi

# Execute with explicit PYTHONPATH in the command
PYTHONPATH="${PWD}:${PYTHONPATH}" python3 -m src.nmf_pca.fit \
  --region "${REGION}" \
  --data-dir data \
  --lower-clip "${LOWER}" \
  --upper-clip "${UPPER}" \
  --input-len "${INPUT_LEN}" \
  --method nmf \
  --max-iter 400

echo "Training completed for ${REGION}. Check models/nmf_pca/${REGION}/nmf/ for output files."

