#!/bin/bash
#
# Placeholder lightweight Slurm test for the EM mixture model detector.

#SBATCH --job-name=test_em
#SBATCH --output=logs/test_em_%j.out
#SBATCH --error=logs/test_em_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2000

echo "EM mixture model test Slurm script is not yet implemented."
exit 1

