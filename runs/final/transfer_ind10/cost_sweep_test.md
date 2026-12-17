Sharpe ratio at different trading costs (agents are NOT retrained).

| name | 0 bps | 5 bps | 10 bps | 25 bps | 50 bps |
|---|---|---|---|---|---|
| Equal weight (1/N) | 0.74 | 0.73 | 0.73 | 0.72 | 0.71 |
| Momentum 12-1 | 0.79 | 0.77 | 0.76 | 0.71 | 0.63 |
| Minimum variance | 0.69 | 0.68 | 0.68 | 0.66 | 0.63 |
| Vol-managed 1/N | 0.68 | 0.66 | 0.65 | 0.61 | 0.54 |
| dpg_gru (ensemble) | 0.61 | 0.53 | 0.44 | 0.19 | -0.23 |
| dpg_mlp (ensemble) | 0.68 | 0.61 | 0.55 | 0.35 | 0.02 |
| dpg_tf_lam0 (ensemble) | 0.8 | 0.75 | 0.7 | 0.56 | 0.31 |
| dpg_tf_nocost (ensemble) | 0.7 | 0.6 | 0.49 | 0.19 | -0.31 |
| dpg_tf_nocross (ensemble) | 0.65 | 0.57 | 0.5 | 0.26 | -0.12 |
| dpg_tf (ensemble) | 0.5 | 0.44 | 0.39 | 0.24 | -0.02 |
| ppo_gru (ensemble) | 0.8 | 0.79 | 0.78 | 0.75 | 0.7 |
| ppo_mlp (ensemble) | 0.74 | 0.73 | 0.73 | 0.72 | 0.7 |
| ppo_tf (ensemble) | 0.78 | 0.77 | 0.76 | 0.71 | 0.64 |
