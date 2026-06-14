# Research Idea Report

**Direction**: TIME-MOE fraud detection optimization - router collapse fix, sequence length extension, cold start prevention
**Date**: 2026-06-12
**Ideas evaluated**: 6 generated → 3 survived filtering → 2 to pilot

---

## Current State Summary

| Metric | Value | Target |
|--------|-------|--------|
| KS | 0.4433 | 0.45 |
| AUC | 0.7944 | - |
| TPR@1%FPR | 0.1652 | - |
| Router State | E2=100% (collapsed) | Balanced |

**Already implemented fixes (2026-06-12)**:
- Temperature annealing (epoch 1-10: T=2.0, epoch 31+: T=0.5)
- Asymmetric load balance loss (only isolated experts, monopoly penalty >70%)
- Dynamic Top-K (cold start: Top-2, stable: Top-1)
- Focal Huber Loss (gamma=2.0, delta=1.0)

**Root cause analysis**: Router collapse persists because L_aux encourages equal flow to all experts, but with 95%+ normal samples, forcing balanced routing pollutes risk experts with white-water traffic.

---

## Literature Landscape

**TIME-MOE (ICLR'25 Spotlight)**: Mixture of Experts for large-scale time series modeling
- 2.4B parameters, shared + isolated experts
- Focal Huber Loss for robustness
- Load balancing auxiliary loss

**Key papers**:
- Zhou et al. "Time-MOE: Mixture of Experts for Large-Scale Time Series Modeling" (2024)
- Shazeer et al. "Outrageously large neural networks: The sparsely-gated MoE" (2017)

**Open problems**:
1. Router collapse in MoE with extreme class imbalance
2. Cold start winner-take-all in early training
3. Sequence length optimization for fraud detection

---

## Recommended Ideas (ranked)

### Idea 1: Diversity-Promoting Router Loss with Expert Dropout — RECOMMENDED

**Hypothesis**: Adding a routing entropy maximization term + expert dropout during training will break the router collapse by encouraging expert diversity while maintaining model quality.

**Minimum experiment**:
- Add routing entropy to auxiliary loss: `L_entropy = -sum(p * log(p))`
- Apply expert dropout (50% probability per isolated expert)
- Train 20 epochs on IEEE fraud data

**Expected outcome**:
- Success: Expert entropy > 0.5, KS > 0.45
- Failure: Router still collapses, entropy stays near 0

**Novelty**: 8/10 — No prior work combines entropy maximization with expert dropout for fraud MoE

**Feasibility**: ~2 GPU hours on server

**Risk**: MEDIUM — entropy maximization might conflict with load balance

---

### Idea 2: Sequence Length Extension to 60 Steps

**Hypothesis**: Extending sequence length from 25 to 60 will capture longer-range temporal patterns and improve KS by 0.02-0.03.

**Minimum experiment**:
- Modify seq_len=60 in preprocessing
- Adjust position embeddings
- Train 15 epochs

**Expected outcome**: KS improvement of 0.02+ or clear negative result

**Novelty**: 7/10 — Not systematically studied in TIME-MOE fraud context

**Risk**: LOW

---

### Idea 3: Gated Residual Connection for Expert Diversity

**Hypothesis**: Learnable gating between shared and isolated expert outputs will improve gradient flow and prevent expert starvation.

**Minimum experiment**:
- Add learnable gate: `output = gate * shared + (1-gate) * isolated`
- Gate computed from input hidden states
- Train 15 epochs

**Expected outcome**: KS > 0.45 or clear negative result

**Novelty**: 6/10 — Related to highway networks and LSTM gates

**Risk**: MEDIUM

---

## Eliminated Ideas

| Idea | Reason eliminated |
|------|-------------------|
| Pre-trained TIME-MOE-50M | Network timeout, cannot download |
| More experts (8 instead of 4) | Likely to worsen collapse |
| Different routing algorithm (k-means) | Too complex for quick pilot |

---

## Pilot Experiment Plan

### Pilot 1: Diversity-Promoting Router Loss + Expert Dropout

Remote training access is provided through private operator configuration.
Public project files must not store hostnames, ports, users, or passwords.

**Code modifications**:
1. Add entropy term to auxiliary loss
2. Add expert dropout during training

**Success metric**: Expert activation entropy > 0.5 after 20 epochs, KS > 0.45

---

## Next Steps

- [ ] Deploy Pilot 1 to server
- [ ] Monitor results
- [ ] Based on Pilot 1: either scale up or pivot to Idea 2
- [ ] Invoke /auto-review-loop if KS > 0.45 achieved

## Server Access

Use the private operator configuration for remote training access.

Code location: `/root/Time-MOE-Fraud/`
