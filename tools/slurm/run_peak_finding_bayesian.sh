#!/bin/bash
#
# Placeholder Slurm job script for Bayesian peak detection.
#
# TODO: update resource requests and command once the driver script is finalized.

#SBATCH --job-name=raman_bayesian
#SBATCH --output=logs/bayesian_%j.out
#SBATCH --error=logs/bayesian_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000

echo "Bayesian peak detection Slurm script is not yet implemented."
exit 1

