#!/bin/bash
#SBATCH --job-name=06_ablations
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/_common.sh
# Each ablation changes exactly one thing relative to dpg_tf.
train dpg_tf 0 1 2 3 4 -- --name dpg_tf_nocross --set model.cross_asset=false   # no cross-asset attention
train dpg_tf 0 1 2 3 4 -- --name dpg_tf_nocost  --set env.cost_bps=0            # trained without trading costs
train dpg_tf 0 1 2 3 4 -- --name dpg_tf_lam0    --set env.risk_lambda=0         # no risk penalty in the reward
echo "end $(date)"
