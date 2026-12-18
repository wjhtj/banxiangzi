# Whole-Body Multi-Contact, Pre-Computed Force & Smooth Gait Ablation (`fig7`)

## Ablation A: Anti-Stagger Smooth Carry Walk (`0.28 m/s`, 4s)
- Before (`backup_v2`) `vx_std=0.0529` (`rev=0.0%`) → After `vx_std=0.0642` (`rev=0.0%`) (`mean_vx=0.236 m/s`, fallen=`False`).

## Ablation B: Payload Limit Sweep Under Unmodified `±14.1 Nm` Wrists (10s Carry + 90° Turn)

| Mass (kg) | Base Survival | Base Max Tilt | Base Peak Wrist% | Ours Mode | Ours Survival | Ours Max Tilt | Mean Chest Force | Mean Forearm Touch | Ours Peak Wrist% | Regrasp |
|---:|:---:|---:|---:|---|:---:|---:|---:|---:|---:|---:|
| 1.2 | 10.0s (OK) | 10.19° | 52.8% | SUSPENDED_FAST | 10.0s (OK) | 9.38° | 0.0 N | 0.6 N | 59.7% | 0 |
| 2.5 | 10.0s (OK) | 17.00° | 63.0% | CHEST_BRACE_CRADLE | 10.0s (OK) | 8.26° | 3.8 N | 42.6 N | 56.8% | 5 |
| 4.0 | 10.0s (OK) | 26.03° | 80.7% | CHEST_BRACE_CRADLE | 10.0s (OK) | 17.64° | 15.5 N | 38.4 N | 62.2% | 5 |
| 5.2 | 10.0s (OK) | 20.37° | 55.8% | CHEST_BRACE_CRADLE | 10.0s (OK) | 15.66° | 13.5 N | 37.2 N | 66.5% | 5 |
| 6.4 | 10.0s (DROP) | 36.32° | 94.8% | CHEST_BRACE_CRADLE | 10.0s (OK) | 26.41° | 27.8 N | 42.7 N | 94.4% | 5 |

## Ablation C: Mid-Walk Slip Impulse @ `3.2 kg` (`In-Walk Regrasp` OFF vs ON)
- `Regrasp OFF`: survival `10.0 s` (dropped=`False`), max tilt `11.13°`, wrist `55.6%`
- `Regrasp ON`: survival `10.0 s` (dropped=`False`), max tilt `12.19°`, wrist `61.1%`, in-stride activations=`5`

- Plot: `experiments/results/plots/fig7_multicontact_payload_and_regrasp.png`
