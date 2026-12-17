# Sourced by every sbatch script. bootstrap_server.sh writes TEAM_DIR.
TEAM_DIR=/data/teams/team10/team10-sectorpilot
cd "$TEAM_DIR" || exit 1
export PYTHONUNBUFFERED=1
mkdir -p logs
echo "job $SLURM_JOB_ID on $(hostname) start $(date)"; nvidia-smi -L
# train <config> <seeds...> [-- extra args]: one process per seed, sequentially, each resumable.
train() {
  local cfg=$1; shift
  local seeds=() extra=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do seeds+=("$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  extra=("$@")
  for s in "${seeds[@]}"; do
    python -m src.train --config "configs/$cfg.yaml" --seed "$s" --resume "${extra[@]}" || exit 1
  done
}
