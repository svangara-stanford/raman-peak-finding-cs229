#!/bin/bash
#
# Placeholder Slurm job script for the NMF/PCA baseline detector.

#SBATCH --job-name=raman_nmf
#SBATCH --output=logs/nmf_pca_%j.out
#SBATCH --error=logs/nmf_pca_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000

echo "NMF/PCA Slurm script is not yet implemented."
exit 1

