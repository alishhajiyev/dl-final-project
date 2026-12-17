#!/bin/bash
#SBATCH --job-name=02_dpg_tf
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/_common.sh
train dpg_tf 0 1 2 3 4
echo "end $(date)"
