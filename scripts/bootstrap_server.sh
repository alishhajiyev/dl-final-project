#!/bin/bash
# One-shot setup + GPU queue on the Academy server. From a JupyterLab terminal:
#
#   cd /data/teams/team10 && git clone <REPO_URL> team10-sectorpilot && cd team10-sectorpilot
#   bash scripts/bootstrap_server.sh            # setup + debug + smoke only
#   bash scripts/bootstrap_server.sh --all      # also queue every training job as a dependency chain
#
# The script is idempotent. The cluster allows one fast-slice job per team at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_DIR="$(pwd)"

echo "== 1. python deps"
python -c "import torch" 2>/dev/null || pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r requirements.txt

echo "== 2. data + tests (CPU)"
[ -f data/processed/splits.json ] || python -m src.data.prepare
python -m pytest -q tests

echo "== 3. slurm config"
sed -i "s|^TEAM_DIR=.*|TEAM_DIR=$REPO_DIR|" slurm/_common.sh
mkdir -p logs

echo "== 4. remaining GPU budget (minutes used so far by the team)"
sshare -U -o Account,User,RawUsage,GrpTRESMins 2>/dev/null || true
sacct -X -S 2026-11-23 -o JobID,JobName%20,State,Elapsed 2>/dev/null | tail -15 || true

submit() { local dep=""; [ -n "${2:-}" ] && dep="--dependency=afterok:$2"; sbatch --parsable $dep "$1"; }
J0=$(submit slurm/00_debug_env.sbatch)
J1=$(submit slurm/01_smoke.sbatch "$J0")
echo "submitted: debug=$J0 smoke=$J1"
if [ "${1:-}" = "--all" ]; then
  J2=$(submit slurm/02_dpg_tf.sbatch "$J1")
  J3=$(submit slurm/03_ppo_tf.sbatch "$J2")
  J4=$(submit slurm/04_mlp.sbatch "$J3")
  J5=$(submit slurm/05_gru.sbatch "$J4")
  J6=$(submit slurm/06_ablations.sbatch "$J5")
  echo "submitted: dpg_tf=$J2 ppo_tf=$J3 mlp=$J4 gru=$J5 ablations=$J6"
fi
cat <<MSG

== next
  squeue --me                              # R running, PD waiting (the reason column says why)
  tail -f logs/01_smoke-$J1.out            # a working pipeline lifts the train reward far above 0
  python scripts/showlog.py runs/<run>/metrics.jsonl
After the jobs complete:
  python -m src.eval.evaluate --part val   # validation tables/figures -> runs/compare_val
MSG
