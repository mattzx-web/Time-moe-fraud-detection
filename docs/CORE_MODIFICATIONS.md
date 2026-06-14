# Core Modifications

This project turns Time-MoE into an anti-fraud sequence model for temporally
shifted financial transaction data. The main implementation is
`fraud_detection/train_timemoe_antifraud_v2.py`.

## Architecture changes

- Anti-corrosion feature path: relative behavior features are generated to
  reduce dependence on absolute transaction amounts and static buckets.
- Causal temporal differencing: differences are computed on the time axis and
  left padded to avoid future leakage.
- Last-token classifier: the classifier reads the last valid transaction token,
  not CLS or mean pooling.
- Strict padding isolation: left-padding masks are used in the dataset,
  Transformer attention, LastToken pooling, MoE routing, and auxiliary loss.
- Hybrid MoE router: a shared expert handles every token while sparse experts
  specialize through Top-K routing.
- Expert capacity control: `expert_capacity_factor` limits each expert's
  token load and prevents unbounded expert monopoly.
- Router stabilization: temperature annealing, Top-K schedules, entropy/load
  losses, monopoly penalties, and max-probability penalties are configurable.
- Time-decay focal loss: recent fraud patterns can receive higher effective
  weight through half-life decay.

## Training loop changes

- Batch-level LR scheduler stepping fixed the main training instability.
- Atomic fixed-name checkpoint writes avoid filling disks with many AUC files.
- Multi-metric checkpointing saves separate best models for AUC, AP, KS, and
  TPR at 1 percent FPR.
- `--best_metric` controls the primary checkpoint and early stopping target.
- Short-run CLI flags expose epochs, patience, focal alpha/gamma, auxiliary
  loss weight, Top-K schedule, and router temperature schedule.

## Current empirical takeaways

- The batch-level LR scheduler fix is the largest observed gain.
- Delaying TopK=1 did not explain the post-epoch-19 degradation.
- Raising the router temperature floor from 0.5 to 1.0 gives only a small AUC
  improvement and does not remove the later AUC decline.
- The next useful direction is business-metric tuning: AP, KS, and
  TPR@1%FPR rather than tiny AUC changes.
