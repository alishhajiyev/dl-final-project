# GPU run queue (team10, one 20 GB slice, 8 h max per job)

Every script sources `slurm/_common.sh`, trains one process per seed and passes `--resume`, so a job
that times out or is cancelled continues from `checkpoints/<run>/last.pt` when it is submitted again.

| # | Script | What | `--time` |
|---|---|---|---|
| 0 | `00_debug_env.sbatch` | torch sees the GPU, unit tests pass (debug slice) | 0:10 |
| 1 | `01_smoke.sbatch` | overfit test + short PPO run | 0:20 |
| 2 | `02_dpg_tf.sbatch` | direct policy gradient, Transformer, seeds 0-4 | 4:00 |
| 3 | `03_ppo_tf.sbatch` | PPO, Transformer, seeds 0-4 | 6:00 |
| 4 | `04_mlp.sbatch` | DPG + PPO with the MLP encoder, seeds 0-4 | 3:00 |
| 5 | `05_gru.sbatch` | DPG + PPO with the GRU encoder, seeds 0-4 | 5:00 |
| 6 | `06_ablations.sbatch` | no cross-asset attention / trained without costs / no risk penalty | 6:00 |

The `--time` values are upper bounds that were set before the first GPU run; the cluster charges the
actual run time only. A job starts only if the remaining budget covers its `--time`, which is why the
limits stay close to the expected durations.

Cluster rules that the queue follows: every job goes through `sbatch` or `srun`, the team runs one
fast-slice job at a time, and jobs that are no longer needed are removed with `scancel`.

An example of a single extra run:

    sbatch --wrap "source slurm/_common.sh; train dpg_tf 0 1 2 -- --name dpg_tf_lb120 --set model.lookback=120" \
           --gres=gpu:2g.20gb:1 --time=02:00:00 --output=logs/%x-%j.out --job-name=lb120
