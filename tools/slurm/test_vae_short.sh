#!/bin/bash

#SBATCH --job-name=vae_test
#SBATCH --output=logs/vae_test_%j.out
#SBATCH --error=logs/vae_test_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G

source ~/.bashrc

mkdir -p logs models/vae_peak_model/a1g parsed_data/vae_cache

# Quick smoke test run
srun python3 -m src.vae_peak_model.train \
  --region a1g \
  --data-dir data \
  --lower-clip 200 --upper-clip 800 \
  --input-len 512 \
  --epochs 3 \
  --batch-size 16 \
  --lr 1e-3 \
  --beta 1e-3 \
  --device cpu \
  --cache-dir parsed_data/vae_cache/a1g \
  --outdir models/vae_peak_model/a1g

srun python3 -m src.vae_peak_model.calibrate_latents \
  --region a1g \
  --input-len 512 \
  --model models/vae_peak_model/a1g/vae_a1g.pt \
  --out-json models/vae_peak_model/a1g/latent_to_peak.json

