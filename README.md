# Time-MoE Fraud Detection

Time-MoE Fraud Detection is a Time-MoE based anti-fraud research project for
financial transaction sequences. It focuses on robust fraud detection under
temporal distribution shift: changing fraud amounts, changing attack cadence,
class imbalance, and unstable Mixture-of-Experts routing.

The project builds on the open Time-MoE implementation and adds a fraud-specific
V2 stack:

- anti-corrosion relative behavior features,
- causal temporal differencing,
- last-valid-transaction classification,
- strict left-padding and PAD isolation,
- hybrid shared+sparse expert routing,
- expert capacity control,
- router load-balancing and monopoly penalties,
- time-decay focal loss,
- multi-metric checkpointing for AUC/AP/KS/TPR@1%FPR.

## Repository layout

```text
.
├── configs/
│   └── antifraud_v2/                 # Reproducible short-run configs
├── docs/
│   ├── CORE_MODIFICATIONS.md         # Engineering and modeling changes
│   └── EXPERIMENTS.md                # Experiment history and decisions
├── fraud_detection/
│   ├── preprocess_antifraud_v2.py    # Anti-corrosion preprocessing path
│   ├── preprocess_ieee.py            # IEEE-CIS preprocessing utilities
│   ├── train_timemoe_antifraud_v2.py # Main GAR anti-fraud trainer
│   ├── eval_oot_antifraud.py         # Out-of-time evaluation
│   └── README_ANTIFRAUD_V2.md        # Detailed method notes
├── time_moe/                         # Time-MoE core model code
├── scripts/                          # Dataset conversion utilities
├── main.py                           # Original Time-MoE training entry
└── run_eval.py                       # Original Time-MoE evaluation entry
```

Large data files, checkpoints, logs, and local server notes are intentionally
ignored. This repository is meant to contain code, configuration, and
reproducible experiment metadata, not private datasets or GPU artifacts.

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Preprocess anti-fraud data:

```bash
python fraud_detection/preprocess_antifraud_v2.py \
  --data_dir /path/to/raw/ieee \
  --output_dir /path/to/preprocessed \
  --seq_len 25 \
  --history_days 28
```

Run the main V2 trainer:

```bash
python fraud_detection/train_timemoe_antifraud_v2.py \
  --data_dir /path/to/preprocessed \
  --output_dir /path/to/outputs/gar_antifraud_v2 \
  --timestamp seq_v1 \
  --seq_len 25 \
  --num_experts 8 \
  --half_life_days 28 \
  --expert_capacity_factor 1.25
```

Run a short AP-focused experiment:

```bash
python fraud_detection/train_timemoe_antifraud_v2.py \
  --data_dir /path/to/preprocessed \
  --output_dir /path/to/outputs/focal_alpha085_ap \
  --timestamp seq_v1 \
  --seq_len 25 \
  --num_experts 8 \
  --epochs 30 \
  --early_stopping_patience 8 \
  --best_metric ap \
  --focal_alpha 0.85 \
  --focal_gamma 2.0 \
  --top_k_switch_epoch 40 \
  --router_temp_low 1.0
```

The trainer writes:

- `best_model_auc.pt`
- `best_model_ap.pt`
- `best_model_ks.pt`
- `best_model_tpr_at_fpr1.pt`
- `best_model.pt` for the selected `--best_metric`
- `training_results_<timestamp>.json`

## Current baseline

The strongest observed short-run AUC baseline is around `0.7986-0.7987`.
Delaying TopK=1 did not materially improve the result. The next research focus
is AP, KS, and TPR@1%FPR, which are more aligned with fraud operations than
small AUC movements.

## Attribution

This repository includes and adapts Time-MoE, an ICLR 2025 Spotlight time-series
foundation model. The anti-fraud components, training loop fixes, routing
stabilization, and experiment structure are added in this project.
