#!/bin/bash
#
# Placeholder Slurm job script for amortized Bayesian peak detection.

#SBATCH --job-name=raman_amortized
#SBATCH --output=logs/amortized_bayes_%j.out
#SBATCH --error=logs/amortized_bayes_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000

echo "Amortized Bayesian Slurm script is not yet implemented."
exit 1

