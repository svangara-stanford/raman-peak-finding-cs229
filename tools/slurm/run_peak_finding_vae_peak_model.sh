#!/bin/bash
#
# Placeholder Slurm job script for the VAE peak model.

#SBATCH --job-name=raman_vae
#SBATCH --output=logs/vae_peak_model_%j.out
#SBATCH --error=logs/vae_peak_model_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000

echo "VAE peak detection Slurm script is not yet implemented."
exit 1

