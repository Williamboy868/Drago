---
name: tuning-playbook
description: Deep Learning Tuning Playbook SOP - Scientific/Nuisance/Fixed HP classification, quasi-random exploration, boundary-saturation checks, variance-aware adoption. Use for Stage 4-5 experiments and any hyperparameter work.
user-invocable: false
---

# Tuning Playbook SOP

## 1. Classify every hyperparameter (write into the sprint README)
- **Scientific**: the variable the hypothesis is about (e.g. attention variant, data mix, tokenizer vocab).
- **Nuisance**: must be re-tuned for each scientific value AND for the baseline: peak LR, warmup,
  LR schedule/decay length, Adam β1/β2/ε, weight decay, batch size, grad-clip, dropout.
- **Fixed**: held constant; each one is a logged caveat on the conclusions (e.g. sequence length, total tokens).

## 2. Exploration before exploitation
- Quasi-random search (Sobol/Halton) over nuisance HPs, same trial budget for every arm.
- Check **boundary saturation**: if the best trial lies on the edge of a search range, widen the range and repeat.
- Record the divergence/infeasible-trial rate per arm; > 20% infeasible → investigate (often LR or init).
- Only then switch to Bayesian/local exploitation around the best region.

## 3. Comparison rules
- Compare arms at their own best nuisance settings, never at shared defaults.
- Re-run the best config of each arm with >= 3 seeds (proxy) to estimate retrain variance.
- Adopt a change only if gain > retrain-variance band AND justifies its complexity.

## 4. LM-specific checks
Loss-vs-tokens curves for each arm on the same token axis; watch loss spikes, grad-norm spikes, logit growth;
compare at matched FLOPs as well as matched tokens; small-scale results are a proxy and transfer must
be argued (e.g. μP-style or scaling-law fit), not assumed.

## 5. Logging
Every trial (including diverged ones): config hash, seed, git SHA, metrics, status → `run_log.jsonl` / MLflow.
