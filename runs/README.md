# Tracked runs

One folder per training run (`<name>_s<seed>/`): `config.yaml`, `metrics.jsonl` (one line per validation
step), `final_metrics.json`, `env.txt`. Comparison outputs: `compare_val/` (validation), `final/` (test,
written once by `python -m src.eval.reproduce`), `deploy_note.json` (CPU benchmark).

Reading validation numbers: an agent's checkpoint is chosen by its validation Sharpe ratio, so its
validation row is optimistic by construction. Baselines have nothing fitted on validation. Only the
test split gives an unbiased comparison.
