---
name: paperbanana-figures
description: Figure SOP - code-only Matplotlib statistical plots from results_canonical.json plus a VLM-critiqued loop for conceptual diagrams (PaperBanana Python API if installed). Use at Stage 8.
user-invocable: false
---

# Figures SOP

## Statistical plots (code only)
Template `paper/figures/make_<name>.py`:
```python
import json, hashlib, pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = pathlib.Path("eval_vault/results_canonical.json")
print("source sha256:", hashlib.sha256(src.read_bytes()).hexdigest())
res = json.loads(src.read_text())
# ... plot IQM with CI error bars from res["metrics"] ...
plt.savefig("paper/figures/<name>.pdf", bbox_inches="tight"); plt.savefig("paper/figures/<name>.png", dpi=200)
```
Standard plots for an LM program: loss vs. tokens (and vs. FLOPs) per arm, scaling-law fits with residuals,
ablation IQM + CI bars, performance profiles, probability-of-improvement intervals.

## Conceptual diagrams
1. Draft (TikZ / Matplotlib / PaperBanana: `asyncio.run(pipeline.generate(...))` via its Python API,
   not stdio MCP, to avoid timeouts).
2. Render PNG, view it with Read, score 1–5 on Faithfulness (matches the method text), Conciseness,
   Readability, Aesthetics. Revise; max 3 rounds. Log to `paper/figures/critique_log.json`.
