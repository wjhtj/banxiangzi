# Frontier Upgrades Ablation Summary (`fig6`)

## Ablation A: Direction 3 — $\mathbb{S}^{63}$ Spherical TTLA (10s Mixed Walk + Turn + Carry w/ 1.6N Drag)

| Variant | Full `vx` RMSE (m/s) | Carry `vx` RMSE (m/s) | Full `wz` RMSE (rad/s) | Mean / Max $\mathbb{S}^{63}$ Angle (deg) | Fallen |
|---|---:|---:|---:|---:|---|
| TTLA OFF (`enable_ttla=False`) | 0.1271 | 0.1154 | 0.1634 | 0.00 / 0.00 | False |
| TTLA ON (`enable_ttla=True`) | 0.1228 | 0.1144 | 0.1443 | 2.71 / 7.23 | False |
| **Relative Change** | **+3.4%** | **+0.8%** | **+11.7%** | active trust-region | — |

## Ablation B: World-IMU Gimbal Carry + Palm Contact Impedance (10s 1.2kg Tote + 90° Turn)

| Variant | Mean Box Tilt (deg) | Max Box Tilt (deg) | Min Palm Touch (N) | Carry Survival (s) | Dropped | Fallen |
|---|---:|---:|---:|---:|---|---|
| Gimbal OFF (`enable_gimbal=False`) | 4.43 | 12.10 | 0.0 | 10.0 | False | False |
| Gimbal ON (`enable_gimbal=True`) | 5.91 | 11.52 | 0.0 | 10.0 | False | False |
| **Relative Change** | **-33.5%** | **+4.7%** | impedance active | — | — | — |

- Plot: `experiments/results/plots/fig6_ttla_and_gimbal_ablation.png`
