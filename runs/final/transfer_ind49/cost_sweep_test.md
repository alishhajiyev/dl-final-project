Sharpe ratio at different trading costs (agents are NOT retrained).

| name | 0 bps | 5 bps | 10 bps | 25 bps | 50 bps |
|---|---|---|---|---|---|
| Equal weight (1/N) | 0.68 | 0.68 | 0.67 | 0.67 | 0.65 |
| Momentum 12-1 | 0.76 | 0.75 | 0.73 | 0.69 | 0.62 |
| Minimum variance | 0.74 | 0.73 | 0.72 | 0.68 | 0.63 |
| Vol-managed 1/N | 0.57 | 0.56 | 0.54 | 0.5 | 0.43 |
| dpg_gru (ensemble) | 0.64 | 0.55 | 0.46 | 0.19 | -0.27 |
| dpg_mlp (ensemble) | 0.57 | 0.49 | 0.41 | 0.18 | -0.21 |
| dpg_tf_lam0 (ensemble) | 0.54 | 0.51 | 0.48 | 0.38 | 0.22 |
| dpg_tf_nocost (ensemble) | 0.67 | 0.55 | 0.43 | 0.06 | -0.54 |
| dpg_tf_nocross (ensemble) | 0.69 | 0.61 | 0.53 | 0.29 | -0.11 |
| dpg_tf (ensemble) | 0.46 | 0.43 | 0.4 | 0.31 | 0.16 |
| ppo_gru (ensemble) | 0.71 | 0.7 | 0.69 | 0.67 | 0.63 |
| ppo_mlp (ensemble) | 0.68 | 0.68 | 0.67 | 0.66 | 0.65 |
| ppo_tf (ensemble) | 0.7 | 0.69 | 0.68 | 0.64 | 0.59 |
