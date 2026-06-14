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
| focal_alpha085_ap | alpha=0.85, primary metric AP, 30 epoch short run | Running | Tests business-metric objective |

Recommended rule for future runs: stop around epoch 20-30 when the curve has
already shown whether it can beat the current AUC/AP/KS/TPR baseline.
