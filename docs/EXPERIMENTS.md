# Experiment Notes

Remote details, passwords, and private hostnames are intentionally excluded
from this public project. The table below records reproducible run settings and
observations.

| Run | Main change | Best observed result | Decision |
| --- | --- | --- | --- |
| maskfix | Left-padding, attention mask, PAD isolation, capacity, aux-loss fixes | AUC 0.7458, AP 0.1667, KS 0.3604 | Stable baseline |
| lrfix | Batch-level LR scheduler step | AUC 0.7986, AP 0.2590, KS 0.4460 | Current AUC baseline |
| top2long | Keep TopK=2 until epoch 40 | Same best epoch as lrfix | TopK switch is not the bottleneck |
| tempfloor1 | Router temperature floor 1.0 | AUC about 0.7987, AP about 0.2649 later | Stop early; weak gain |
| focal_alpha085_ap | alpha=0.85, gamma=2.0, primary metric AP, 30 epoch short run | AUC 0.7958, AP 0.2695, KS 0.4436, TPR@1%FPR 0.2209 | Good balanced focal baseline |
| focal_gamma15_tpr | alpha=0.85, gamma=1.5, primary metric TPR@1%FPR, 30 epoch short run | AUC 0.7927, AP 0.2670, KS 0.4388, TPR@1%FPR 0.2255 | Improves low-FPR recall, weaker AP/AUC |
| focal_alpha075_gamma15_ap | alpha=0.75, gamma=1.5, primary metric AP, 30 epoch short run | AUC 0.7934, AP 0.2740, KS 0.4410, TPR@1%FPR 0.2296 | Current business-metric winner |

Recommended rule for future runs: stop around epoch 20-30 when the curve has
already shown whether it can beat the current AUC/AP/KS/TPR baseline.

## Checkpoint Operating Points

The operating-point evaluator compares saved checkpoints on the same `seq_v1`
test split. It restores the router TopK and temperature from the checkpoint
epoch before scoring, which matters for runs that change routing schedules.

```bash
python fraud_detection/eval_checkpoint_operating_points.py \
  --data_dir /path/to/outputs \
  --timestamp seq_v1 \
  --output_dir /path/to/outputs/checkpoint_operating_points \
  --run alpha085_gamma20_ap=/path/to/outputs/timemoe_antifraud_v2_focal_alpha085_ap \
  --run alpha085_gamma15_tpr=/path/to/outputs/timemoe_antifraud_v2_focal_gamma15_tpr \
  --run alpha075_gamma15_ap=/path/to/outputs/timemoe_antifraud_v2_focal_alpha075_gamma15_ap
```

Remote artifacts from the latest review:

- `/root/Time-MOE-Fraud/outputs/checkpoint_operating_points/checkpoint_operating_points_seq_v1.json`
- `/root/Time-MOE-Fraud/outputs/checkpoint_operating_points/checkpoint_operating_points_seq_v1.csv`

Only the three focal runs currently have `best_model_auc.pt`,
`best_model_ap.pt`, and `best_model_tpr_at_fpr1.pt` checkpoint files. `lrfix`
is still the strongest AUC/KS log baseline, but it cannot be included in this
uniform checkpoint table until matching checkpoint files are available.

| Candidate checkpoint | Epoch | AUC | AP | KS | TPR@0.5%FPR | TPR@1%FPR | TPR@2%FPR | TPR@5%FPR | Precision@top1% | Recall@top1% | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| alpha075_gamma15_ap / best_model_ap | 29 | 0.7822 | 0.2740 | 0.4234 | 0.1880 | 0.2296 | 0.2817 | 0.3785 | 0.5756 | 0.1816 | Best AP and low-FPR recall |
| alpha085_gamma20_ap / best_model_ap | 29 | 0.7891 | 0.2695 | 0.4307 | 0.1802 | 0.2209 | 0.2777 | 0.3841 | 0.5585 | 0.1762 | Better balance if AUC/KS matter |
| alpha085_gamma20_ap / best_model_auc | 23 | 0.7958 | 0.2662 | 0.4438 | 0.1703 | 0.2152 | 0.2810 | 0.3888 | 0.5359 | 0.1690 | Best focal AUC/KS checkpoint |
| alpha085_gamma15_tpr / best_model_ap | 29 | 0.7833 | 0.2670 | 0.4232 | 0.1861 | 0.2255 | 0.2787 | 0.3760 | 0.5640 | 0.1779 | Recall-oriented but dominated by alpha075_gamma15_ap |

## Current Interpretation

The focal short runs exposed a clean tradeoff:

- `lrfix` remains the strongest observed AUC/KS baseline from logs.
- `alpha085_gamma20_ap` is the most balanced focal configuration.
- `alpha075_gamma15_ap` is the best business operating point so far: it wins
  AP, TPR@0.5%FPR, TPR@1%FPR, and precision/recall at top 1 percent.

The next high-value work is not another alpha/gamma sweep. The useful sequence
is:

1. Preserve the operating-point evaluator in the public project.
2. If business recall is the target, reproduce `alpha075_gamma15_ap` with a new
   seed before claiming it as robust.
3. If ranking stability is the target, compare against `lrfix` with recovered
   or regenerated multi-metric checkpoints.
4. Run small MoE stability ablations only after the operating-point choice is
   fixed: `l_aux_weight`, router temperature floor, or TopK schedule.
