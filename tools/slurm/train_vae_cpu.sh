#!/bin/bash

#SBATCH --job-name=vae_cpu_both
#SBATCH --output=logs/vae_cpu_both_%j.out
#SBATCH --error=logs/vae_cpu_both_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G

# --- ENV SETUP ---
source ~/.bashrc
conda activate raman-peak-finding

# Ensure directories exist
mkdir -p logs models/vae_peak_model/a1g models/vae_peak_model/carbon parsed_data/vae_cache

# --- A1g TRAIN ---
srun python -m src.vae_peak_model.train \
  --region a1g \
  --data-dir data \
  --lower-clip 200 --upper-clip 800 \
  --input-len 768 \
  --epochs 60 \
  --batch-size 64 \
  --lr 1e-3 \
  --beta 1e-3 \
  --device cpu \
  --cache-dir parsed_data/vae_cache/a1g \
  --outdir models/vae_peak_model/a1g

# --- A1g CALIBRATE ---
srun python -m src.vae_peak_model.calibrate_latents \
  --region a1g \
  --input-len 768 \
  --model models/vae_peak_model/a1g/vae_a1g.pt \
  --out-json models/vae_peak_model/a1g/latent_to_peak.json

# --- CARBON TRAIN ---
srun python -m src.vae_peak_model.train \
  --region carbon \
  --data-dir data \
  --lower-clip 800 --upper-clip 2000 \
  --input-len 1024 \
  --epochs 60 \
  --batch-size 64 \
  --lr 1e-3 \
  --beta 1e-3 \
  --device cpu \
  --cache-dir parsed_data/vae_cache/carbon \
  --outdir models/vae_peak_model/carbon

# --- CARBON CALIBRATE ---
srun python -m src.vae_peak_model.calibrate_latents \
  --region carbon \
  --input-len 1024 \
  --model models/vae_peak_model/carbon/vae_carbon.pt \
  --out-json models/vae_peak_model/carbon/latent_to_peak.json

