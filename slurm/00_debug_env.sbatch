#!/bin/bash
#SBATCH --job-name=00_debug_env
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
source slurm/_common.sh
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m pytest -q tests
echo "end $(date)"
