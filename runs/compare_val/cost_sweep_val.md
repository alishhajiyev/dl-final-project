Sharpe ratio at different trading costs (agents are NOT retrained).

| name | 0 bps | 5 bps | 10 bps | 25 bps | 50 bps |
|---|---|---|---|---|---|
| Equal weight (1/N) | 0.24 | 0.23 | 0.23 | 0.22 | 0.21 |
| Momentum 12-1 | 0.21 | 0.2 | 0.19 | 0.15 | 0.08 |
| Minimum variance | 0.28 | 0.27 | 0.26 | 0.24 | 0.19 |
| Vol-managed 1/N | 0.25 | 0.24 | 0.22 | 0.19 | 0.12 |
| dpg_gru (ensemble) | 0.37 | 0.29 | 0.21 | -0.02 | -0.4 |
| dpg_mlp (ensemble) | 0.51 | 0.45 | 0.38 | 0.19 | -0.13 |
| dpg_tf_lam0 (ensemble) | 0.7 | 0.67 | 0.65 | 0.57 | 0.45 |
| dpg_tf_nocost (ensemble) | 0.48 | 0.4 | 0.31 | 0.05 | -0.38 |
| dpg_tf_nocross (ensemble) | 0.42 | 0.36 | 0.3 | 0.14 | -0.15 |
| dpg_tf (ensemble) | 1.08 | 1.05 | 1.02 | 0.93 | 0.79 |
| ppo_gru (ensemble) | 0.29 | 0.28 | 0.27 | 0.25 | 0.21 |
| ppo_mlp (ensemble) | 0.24 | 0.24 | 0.24 | 0.22 | 0.21 |
| ppo_tf (ensemble) | 0.33 | 0.32 | 0.31 | 0.27 | 0.21 |
