#!/bin/bash
#
# Placeholder Slurm job script for EM mixture model peak detection.

#SBATCH --job-name=raman_em
#SBATCH --output=logs/em_mixture_model_%j.out
#SBATCH --error=logs/em_mixture_model_%j.err
#SBATCH --time=08:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000

echo "EM mixture model Slurm script is not yet implemented."
exit 1

