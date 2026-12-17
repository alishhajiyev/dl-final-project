Sharpe ratio at different trading costs (agents are NOT retrained).

| name | 0 bps | 5 bps | 10 bps | 25 bps | 50 bps |
|---|---|---|---|---|---|
| Equal weight (1/N) | 0.66 | 0.66 | 0.65 | 0.65 | 0.63 |
| Momentum 12-1 | 0.8 | 0.79 | 0.78 | 0.74 | 0.67 |
| Minimum variance | 0.69 | 0.68 | 0.67 | 0.65 | 0.6 |
| Vol-managed 1/N | 0.54 | 0.52 | 0.51 | 0.47 | 0.39 |
| dpg_gru (ensemble) | 0.69 | 0.6 | 0.51 | 0.24 | -0.2 |
| dpg_mlp (ensemble) | 0.48 | 0.41 | 0.33 | 0.12 | -0.24 |
| dpg_tf_lam0 (ensemble) | 0.46 | 0.42 | 0.39 | 0.29 | 0.12 |
| dpg_tf_nocost (ensemble) | 0.66 | 0.55 | 0.44 | 0.1 | -0.47 |
| dpg_tf_nocross (ensemble) | 0.65 | 0.57 | 0.49 | 0.25 | -0.13 |
| dpg_tf (ensemble) | 0.46 | 0.43 | 0.4 | 0.29 | 0.12 |
| ppo_gru (ensemble) | 0.7 | 0.69 | 0.68 | 0.66 | 0.61 |
| ppo_mlp (ensemble) | 0.66 | 0.66 | 0.65 | 0.64 | 0.63 |
| ppo_tf (ensemble) | 0.68 | 0.67 | 0.66 | 0.62 | 0.56 |
