#!/bin/bash
#
# Placeholder lightweight Slurm test for the NMF/PCA baseline detector.

#SBATCH --job-name=test_nmf
#SBATCH --output=logs/test_nmf_%j.out
#SBATCH --error=logs/test_nmf_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2000

echo "NMF/PCA test Slurm script is not yet implemented."
exit 1

