#!/bin/bash
#SBATCH --job-name=04_mlp
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/_common.sh
train dpg_mlp 0 1 2 3 4
train ppo_mlp 0 1 2 3 4
echo "end $(date)"
