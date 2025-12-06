#!/bin/bash
#
# Placeholder lightweight Slurm test for Bayesian peak detection.

#SBATCH --job-name=test_bayesian
#SBATCH --output=logs/test_bayesian_%j.out
#SBATCH --error=logs/test_bayesian_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2000

echo "Bayesian test Slurm script is not yet implemented."
exit 1

