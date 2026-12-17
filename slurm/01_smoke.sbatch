#!/bin/bash
#SBATCH --job-name=01_smoke
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/_common.sh
python -m src.train --config configs/smoke_overfit.yaml     # a working pipeline lifts train_reward far above 0
python -m src.train --config configs/smoke_ppo.yaml
echo "end $(date)"
