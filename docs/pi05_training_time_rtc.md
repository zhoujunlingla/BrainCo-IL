# Training-time real-time chunking for π0.5

For a chunk of 32 actions, sample a delay `d`, keep the first `d` actions clean,
and compute the flow loss on the remaining actions. At inference, supply the
committed actions as the prefix. Hard-prefix sampling keeps them fixed throughout
denoising. The CUDA path masks padded token and attention rows before the FP8
projections so unused rows cannot affect the valid activations.

## Experiment YAML

Add these fields to a π0.5 experiment with its own dataset and training settings.

```yaml
base: pi05
policy:
  action_horizon: 32
model:
  training_time_rtc:
    enabled: true
    max_delay: 16
    delay_distribution: exp
    exp_decay: 0.35
    zero_delay_prob: 0.2
    clean_time: 0.0
```

With `strategy: rtc`, checkpoints carrying this configuration default to
`training_time_hard_prefix` and also support `guided`. Delay 17 exceeds this
configuration's limit. Legacy checkpoints default to guided RTC. The deployment
contract stays at v1.

## Apple open-loop evaluation

On one A100-SXM4-80GB, batch size 16, the RBA training speedup was 1.4011×.
Timing, numerical equivalence and checkpoint restoration passed. Both five-epoch
checkpoints were evaluated at step 8664 on 32 matched windows with the same
noise per window. MAE and RMSE cover only the suffix `[d:32]`. The prefix error
is the largest absolute deviation from the supplied actions. These are offline
measurements.

| Mode | d | Baseline MAE (rad) | TT-RTC MAE (rad) | TT-RTC RMSE (rad) | TT-RTC prefix error (rad) |
|---|---:|---:|---:|---:|---:|
| standard | 0 | 0.0066631 | 0.0070459 | 0.0121214 | — |
| training_time_hard_prefix | 0 | 0.0066567 | 0.0070363 | 0.0121105 | — |
| training_time_hard_prefix | 4 | 0.0097545 | 0.0062203 | 0.0110654 | 0.0000000 |
| training_time_hard_prefix | 8 | 0.0119978 | 0.0061210 | 0.0109325 | 0.0000000 |
| training_time_hard_prefix | 16 | 0.0168625 | 0.0061541 | 0.0111858 | 0.0000000 |
| guided | 4 | 0.0066533 | 0.0069027 | 0.0118591 | 0.0777261 |
| guided | 8 | 0.0066433 | 0.0068484 | 0.0117598 | 0.0796744 |

## RTX 5090 PyTorch engine validation

The padding fix was checked on the legacy Apple checkpoint (2026-12-24, step
8664) with hard-prefix mode explicitly selected. The table compares suffixes
against JAX for episode 0, frames 0 through 28 at stride 4. Both precisions
reused one graph and rejected delay 17.

| d | BF16 mean absolute difference (rad) | FP8 mean absolute difference (rad) | Max prefix error (rad) |
|---:|---:|---:|---:|
| 0 | 0.00037758 | 0.00065998 | 0.0 |
| 4 | 0.00038493 | 0.00067617 | 0.0 |
| 8 | 0.00037782 | 0.00067205 | 0.0 |
| 16 | 0.00038977 | 0.00067232 | 0.0 |

FP8 latency on the same legacy checkpoint, 20 paired rounds in one process.
Wall time includes policy input and output conversion.

| Mode | d | Engine p50 / min (ms) | Wall p50 / min (ms) |
|---|---:|---:|---:|
| standard | 0 | 39.23 / 33.01 | 39.81 / 33.52 |
| training_time_hard_prefix | 4 | 43.70 / 36.01 | 44.36 / 36.93 |
| training_time_hard_prefix | 16 | 42.97 / 33.92 | 43.83 / 34.42 |
| guided | 4 | 62.64 / 49.17 | 63.23 / 49.86 |
