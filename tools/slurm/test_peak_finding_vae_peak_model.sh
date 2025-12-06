#!/bin/bash
#
# Placeholder lightweight Slurm test for the VAE peak model detector.

#SBATCH --job-name=test_vae
#SBATCH --output=logs/test_vae_%j.out
#SBATCH --error=logs/test_vae_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2000

echo "VAE peak model test Slurm script is not yet implemented."
exit 1

