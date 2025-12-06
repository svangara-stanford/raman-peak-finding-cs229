#!/bin/bash
#
# Placeholder lightweight Slurm test for the amortized Bayesian detector.

#SBATCH --job-name=test_amortized
#SBATCH --output=logs/test_amortized_%j.out
#SBATCH --error=logs/test_amortized_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2000

echo "Amortized Bayesian test Slurm script is not yet implemented."
exit 1

