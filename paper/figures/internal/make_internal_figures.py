"""Internal figures 1-7 of the 138M main run d138-main-a (spec: rfcs/FIGURE_PLAN_138M.md).

Run from the repo root, with PYTHONUTF8=1:
uv run --no-project --with matplotlib --with pyyaml python paper/figures/internal/make_internal_figures.py
Reads only the files in INPUTS. Writes fig*.png, fig*.svg and README.md next to this script.
Every plotted value comes from those files. Constants typed here are styling, unit scales
(1e9 tokens), the plan's running-median window (200 logged points) and the plan's labels.
"""
import hashlib
import json
import math
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

OUT = pathlib.Path(__file__).resolve().parent
ROOT = OUT.parents[2]
LOGS = ROOT / "state/handoff/main_run_logs"

SESSION_FILES = [LOGS / n for n in (
    "20261221T023632Z-489825.jsonl", "20261222T022440Z-369ec5.jsonl",
    "20261223T015017Z-ad2283.jsonl", "20261223T155124Z-df8261.jsonl")]
LR_RUNS = ["lr138a", "lr138b", "lr138c"]
LR_FILES = [LOGS / f"{r}.jsonl" for r in LR_RUNS]
DECISION = LOGS / "lr138_decision.json"
MANIFEST = LOGS / "d138-main-a_run_manifest.json"
MIX = LOGS / "akan_mix_stable_vs_decay.json"
CFG_MAIN = ROOT / "configs/train/main_d138.yaml"
CFG_RECIPE = ROOT / "configs/train/recipes/c1_s1a.yaml"
INPUTS = SESSION_FILES + LR_FILES + [DECISION, MANIFEST, MIX, CFG_MAIN, CFG_RECIPE]

HASH = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}


def rel(p):
    return p.relative_to(ROOT).as_posix()


def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data
manifest = read_json(MANIFEST)
decision = read_json(DECISION)
mix = read_json(MIX)
cfg_main = yaml.safe_load(CFG_MAIN.read_text(encoding="utf-8"))
recipe = yaml.safe_load(CFG_RECIPE.read_text(encoding="utf-8"))

sessions = [read_jsonl(p) for p in SESSION_FILES]
events = [e for s in sessions for e in s]
steps = [e for e in events if e["event"] == "step"]
assert len({e["step"] for e in steps}) == len(steps), "duplicate step events across sessions"
assert all(a["step"] < b["step"] and a["tokens"] < b["tokens"] for a, b in zip(steps, steps[1:]))
heldout = sorted((e for e in events if e["event"] == "heldout_val"), key=lambda e: e["fraction"])
assert [e["fraction"] for e in heldout] == cfg_main["eval_fracs"], "held-out events do not match config"
assert not any("T_clean" in e for e in heldout), "T_clean is present: the footnote would be wrong"
held = {e["fraction"]: e for e in heldout}

TOTAL = cfg_main["total_tokens"]
BOUND_FRAC = next(p["end"] for p in recipe["phases"] if p["name"] == "stable")
BOUND = BOUND_FRAC * TOTAL / 1e9
END = TOTAL / 1e9
RESUMES = [e["tokens_seen"] / 1e9 for e in events if e["event"] == "resumed"]
MILESTONES = [f * END for f in cfg_main["milestone_fracs"]]
tok = [e["tokens"] / 1e9 for e in steps]

skip_events = sorted((e for e in events if e["event"] == "step_skipped_nonfinite"), key=lambda e: e["step"])
n_skipped = steps[-1]["skipped_total"]
n_spikes = max(e["spike_count"] for e in steps)
n_steps = manifest["total_steps"]
assert n_skipped == len(skip_events)
assert all(math.isfinite(e["loss"]) for e in steps)
inf_grad = [e["step"] for e in steps if not math.isfinite(e["grad_norm"])]
assert set(inf_grad) <= {e["step"] for e in skip_events}, "non-finite gradient norm outside a skipped step"
tps_median = [statistics.median(e["tokens_per_s"] for e in s if e["event"] == "step") for s in sessions]

# ---------------------------------------------------------------- style
W = 9.0 / 2.54  # 9 cm, final size
FS = 11
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.spines.right": False, "axes.spines.top": False, "hatch.linewidth": 0.6,
    "svg.hashsalt": "drago-internal", "svg.fonttype": "path",
})
BLUE, ORANGE, BLACK, GREEN, GREY = "#0072B2", "#D55E00", "#000000", "#00755A", "#555555"
STYLE = {"EN": dict(color=BLUE, ls="-", marker="o"), "T": dict(color=ORANGE, ls="--", marker="s"),
         "F": dict(color=BLACK, ls=":", marker="^")}
NAME = {"EN": "English", "T": "Twi", "F": "Fante"}
LABEL_INTERNAL = ("Internal, descriptive, not for the paper. Training log, not a reported result.")


class Page:
    """A 9 cm wide figure built top-down in inches."""

    def __init__(self, height):
        self.fig = plt.figure(figsize=(W, height))
        self.h = height
        self.y = 0.08  # inches from the top
        self.legends = []  # (legend, inches from the top)

    def wrap(self, text, size, width_in, weight="normal"):
        r = self.fig.canvas.get_renderer()
        probe = self.fig.text(0, 0, "", fontsize=size, fontweight=weight)
        lines, cur = [], ""
        for word in text.split():
            trial = (cur + " " + word).strip()
            probe.set_text(trial)
            if cur and probe.get_window_extent(r).width > width_in * self.fig.dpi:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
        probe.remove()
        return lines

    def text(self, text, size=FS, gap=0.07, color="black", weight="normal"):
        lines = self.wrap(text, size, W - 0.16, weight)
        self.fig.text(0.08 / W, 1 - self.y / self.h, "\n".join(lines), ha="left", va="top",
                      fontsize=size, color=color, fontweight=weight, linespacing=1.2)
        self.y += len(lines) * size * 1.22 / 72 + gap

    def legend(self, **kw):
        leg = self.fig.legend(loc="upper left", bbox_to_anchor=(0, 1 - self.y / self.h), frameon=False,
                              borderaxespad=0.1, **kw)
        self.legends.append((leg, self.y))
        self.fig.canvas.draw()
        self.y += leg.get_window_extent().height / self.fig.dpi + 0.05

    def title(self, text):
        self.text(text, size=12, weight="bold", gap=0.08)

    def skip(self, inches):
        self.y += inches

    def axes(self, height, left=0.72, right=0.22):
        ax = self.fig.add_axes([left / W, 1 - (self.y + height) / self.h,
                                (W - left - right) / W, height / self.h])
        self.y += height
        return ax

    def save(self, name, alt):
        self.text(LABEL_INTERNAL, color=GREY, gap=0.0)
        # trim the canvas to the content, keeping every element at the same place from the top
        new_h = self.y + 0.08
        for ax in self.fig.axes:
            if ax.get_axes_locator() is not None:
                continue
            x0, y0, w, h = ax.get_position().bounds
            top = (1 - y0 - h) * self.h
            ax.set_position([x0, 1 - (top + h * self.h) / new_h, w, h * self.h / new_h])
        for t in self.fig.texts:
            x, y = t.get_position()
            t.set_position((x, 1 - (1 - y) * self.h / new_h))
        for leg, top in self.legends:
            leg.set_bbox_to_anchor((0, 1 - top / new_h), transform=self.fig.transFigure)
        self.fig.set_size_inches(W, new_h)
        self.check(name)
        self.fig.savefig(OUT / f"{name}.png", dpi=300)
        self.fig.savefig(OUT / f"{name}.svg", metadata={"Date": None, "Description": alt, "Title": name})
        plt.close(self.fig)

    def check(self, name):
        """Refuse text that leaves the canvas or is under the minimum size."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        box = self.fig.bbox
        for t in self.fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text().strip():
                continue
            b = t.get_window_extent(r)
            if b.x0 < -1 or b.x1 > box.width + 1 or b.y0 < -1 or b.y1 > box.height + 1:
                # tick labels outside the axis limits are never drawn
                if t.get_text().replace(".", "").replace("\u2212", "").isdigit():
                    continue
                print(f"WARNING {name}: text outside canvas: {t.get_text()[:50]!r}")
            assert t.get_fontsize() >= FS, (name, t.get_text())


def marks(ax, sessions_too=True, decay_label=False, session_labels=False, pct_axis=False, xticks=True):
    """Plan marks: hatched decay region, boundary line, session lines, milestone ticks."""
    ax.axvspan(BOUND, END, facecolor="none", edgecolor="#d4d4d4", hatch="//", lw=0, zorder=0)
    ax.axvline(BOUND, color="black", lw=1.3, zorder=1)
    if sessions_too:
        for x in RESUMES:
            ax.axvline(x, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, END)
    major = [i * END / 3 for i in range(4)]
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_minor_locator(FixedLocator(MILESTONES))
    ax.tick_params(axis="x", which="minor", length=3)
    ax.tick_params(axis="x", which="major", length=6, labelbottom=xticks)
    ax.set_xticklabels([f"{x:.0f}" for x in major])
    trans = ax.get_xaxis_transform()
    if session_labels:
        edges = [0.0] + RESUMES + [END]
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            ax.text((a + b) / 2, 1.02, f"S{i + 1}", transform=trans, ha="center", va="bottom")
    if decay_label:
        ax.text(BOUND - 0.04, 0.97, "decay starts", transform=trans, ha="right", va="top",
                bbox=dict(fc="white", ec="none", pad=1))
    if pct_axis:
        top = ax.secondary_xaxis("top", functions=(lambda x: x / END * 100, lambda p: p / 100 * END))
        top.set_xticks([0, 20, 40, 60, 80, 100])
        top.set_xlabel("% of run", labelpad=4)


XLABEL = "Tokens seen (billions)"
CAPTIONS, ALTS, QUESTIONS, TITLES_OUT = {}, {}, {}, {}


def register(name, question, caption, numbers, note=None):
    QUESTIONS[name], CAPTIONS[name] = question, caption
    ALTS[name] = caption + " Key numbers: " + numbers
    TITLES_OUT[name] = note


# ---------------------------------------------------------------- figure 1
def running_median(v, n=200):
    half = n // 2
    return [statistics.median(v[max(0, i - half):i + half]) for i in range(len(v))]


def fig1():
    loss = [e["loss"] for e in steps]
    p = Page(14)
    p.title("Did training run smoothly?")
    p.text("(a) Training loss, nats per token. Lower is better.")
    p.skip(0.3)
    ax = p.axes(2.0, left=0.62)
    ymax, ymin = 5.0, math.floor(min(loss) * 2) / 2
    ax.plot(tok, loss, ls="none", marker=".", ms=2.5, color=BLUE, alpha=0.18, mew=0, rasterized=True)
    ax.plot(tok, running_median(loss), color=BLACK, lw=2)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Loss (nats/token)")
    marks(ax, session_labels=True, decay_label=True, xticks=True)
    ax.set_xlabel(XLABEL)
    p.skip(0.55)
    off = sum(v > ymax for v in loss)
    p.text(f"Dots: logged values. Black line: running median of 200 logged points. The y axis does "
           f"not start at zero; {off} early warm-up points (up to {max(loss):.1f}) are above it.")
    p.text("About 97% of training tokens are English, so this line mostly shows English. "
           "It says nothing about Twi.", gap=0.14)

    p.text("(b) Speed: median of each session, thousand tokens per second.")
    p.skip(0.22)
    ax = p.axes(1.35, left=0.62)
    edges = [0.0] + RESUMES + [END]
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        v = tps_median[i] / 1000
        ax.hlines(v, a, b, color=BLACK, lw=2.5)
        ax.text((a + b) / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_ylim(0, max(tps_median) / 1000 * 1.3)
    ax.set_ylabel("k tokens/s")
    marks(ax, session_labels=True, xticks=False)
    p.skip(0.15)
    p.text("Skipped steps so far (each mark is one skip)")
    p.skip(0.05)
    ax = p.axes(0.85, left=0.62)
    x = [e["step"] for e in skip_events]
    step_no = [e["step"] for e in steps]
    xt = [tok[max(i for i, s in enumerate(step_no) if s <= k)] for k in x]
    cum = list(range(1, len(x) + 1))
    ax.step([0] + xt + [END], [0] + cum + [cum[-1]], where="post", color=GREY, lw=1)
    ax.plot(xt, cum, ls="none", marker="x", color=BLACK, ms=7, mew=1.8)
    ax.set_ylim(0, n_skipped + 1)
    ax.set_yticks([0, n_skipped])
    ax.set_ylabel("steps")
    marks(ax)
    ax.set_xlabel(XLABEL)
    p.skip(0.55)
    p.text(f"{n_skipped} skipped steps out of {n_steps:,} (non-finite gradient in fp16); "
           f"{n_spikes} loss spikes; every logged loss is finite ({len(inf_grad)} logged gradient norm was "
           "infinite, at a skipped step).", weight="bold")
    p.text(f"Dashed lines: session breaks (S1 to S4). Solid line and hatching: decay phase, the "
           f"last {100 - BOUND_FRAC * 100:.0f}% of training, when the learning rate is lowered.")
    cap = (f"The run trained for {END:.1f} billion tokens over four Kaggle sessions. The loss fell "
           f"steadily, with no crashes or spikes, and only {n_skipped} of {n_steps:,} steps were skipped. "
           f"Throughput fell from about {tps_median[0] / 1000:.1f} to about {tps_median[2] / 1000:.1f} "
           f"thousand tokens per second over the first three sessions and was "
           f"{tps_median[3] / 1000:.1f} thousand in the fourth; the reasons are not yet known.")
    nums = (f"running median loss ends at {running_median(loss)[-1]:.2f} nats per token; median speed by "
            f"session {', '.join(f'{v / 1000:.1f}' for v in tps_median)} thousand tokens per second.")
    register("fig1_smooth_run", "Did training run smoothly?", cap, nums,
             "Caption differs from the plan: the plan's throughput sentence covered a steady fall across "
             "all sessions, but session 4 was the fastest.")
    p.save("fig1_smooth_run", ALTS["fig1_smooth_run"])


# ---------------------------------------------------------------- figure 2
def fig2():
    runs = decision["runs"]
    lrs = [runs[r]["lr"] for r in LR_RUNS]
    scores = [runs[r]["e1"] for r in LR_RUNS]
    margin, picked = decision["margin"], decision["picked"]
    best = min(scores)
    p = Page(14)
    p.title("How was the learning rate chosen?")
    p.text("(a) Score of three short trial runs: half English, half clean Twi (T-clean), "
           "nats per byte. Lower is better.")
    p.skip(0.08)
    ax = p.axes(2.35, left=0.92)
    ax.set_xscale("log")
    ax.set_xlim(lrs[0] / 1.45, lrs[-1] * 1.45)
    ylo, yhi = best - 2.2 * margin, max(scores) + 0.8 * margin
    ax.set_ylim(ylo, yhi)
    ax.axhspan(best, best + margin, facecolor="#eeeeee", edgecolor="#999999", hatch="..", lw=0.6)
    ax.plot(lrs, scores, ls="none", marker="o", ms=8, color=BLACK)
    for x, y in zip(lrs, scores):
        ax.text(x, y + 0.0014, f"{y:.3f}", ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.5))
    cx, cy = runs[picked]["lr"], runs[picked]["e1"]
    ax.plot([cx], [cy], ls="none", marker="o", ms=19, mfc="none", mec=ORANGE, mew=2.2)
    ax.annotate("chosen", xy=(cx, cy), xytext=(cx, best - 1.3 * margin), ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=BLACK, shrinkB=11))
    ax.text(lrs[-1] * 1.35, best - 0.35 * margin, "shaded: within\nthe margin\n= a tie",
            ha="right", va="top")
    ax.xaxis.set_major_locator(FixedLocator(lrs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{v:.5f}".rstrip("0") for v in lrs])
    ax.set_xlabel("Peak learning rate (log scale)")
    ax.set_ylabel("Score (nats/byte)\nlower is better")
    p.skip(0.55)
    p.text(f"Chosen: the lowest learning rate among the tied runs (rule set in advance). "
           f"Margin: {margin} nats per byte. The y axis does not start at zero.")
    p.text("Nats per byte: how surprised the model is, on average, by each byte of text it has "
           "never seen. A byte is about one letter. Lower is better.", gap=0.16)

    p.text("(b) Training loss of the three runs, nats per token. Lower is better.")
    p.skip(0.08)
    ax = p.axes(1.7, left=0.62, right=0.25)
    styles = [dict(color=BLUE, ls="-", marker="o"), dict(color=ORANGE, ls="--", marker="s"),
              dict(color=BLACK, ls=":", marker="^")]
    ends, xmax = [], 0
    for i, (path, lr, st) in enumerate(zip(LR_FILES, lrs, styles)):
        ev = [e for e in read_jsonl(path) if e["event"] == "step"]
        x = [e["tokens"] / 1e9 for e in ev]
        y = [e["loss"] for e in ev]
        xmax = max(xmax, x[-1])
        ends.append(y[-1])
        ax.plot(x, y, lw=1.6, ms=5, markevery=(i * 2, 6), label=f"{lr:.5f}".rstrip("0"), **st)
    ax.set_xlim(0, xmax * 1.03)
    ax.set_xticks([0, 0.01, 0.02, 0.03])
    ax.set_ylabel("Loss (nats/token)")
    ax.set_xlabel(XLABEL)
    ax.legend(title="Peak learning rate", title_fontsize=FS, frameon=False, handlelength=2.6)
    p.skip(0.55)
    p.text(f"Each trial run is {xmax / END * 100:.0f}% of the main run's length. The y axis does not "
           f"start at zero.")
    cap = ("Three short trial runs tested three learning rates. Two scored within the pre-set margin of "
           "each other, and the rule set in advance picked the lower one. These runs are "
           f"{xmax / END * 100:.0f}% of the main run's length; they check for a badly wrong setting, "
           "not for the best one.")
    nums = "; ".join(f"learning rate {lr:.5f} scored {s:.4f}" for lr, s in zip(lrs, scores)) + \
           f" nats per byte; margin {margin}; chosen {cx:.5f}."
    register("fig2_lr_choice", "How was the learning rate chosen?", cap, nums)
    p.save("fig2_lr_choice", ALTS["fig2_lr_choice"])


# ---------------------------------------------------------------- figure 3
def fig3():
    lr = [e["lr"] for e in steps]
    peak = manifest["peak_lr"]
    warm_end = next(t for t, v in zip(tok, lr) if v >= peak * (1 - 1e-9))
    final_pct = lr[-1] / peak * 100
    p = Page(10)
    p.title("What did the learning rate do?")
    p.text("The learning rate is the size of each training step.")
    p.skip(0.62)
    ax = p.axes(2.0, left=0.72)
    ax.plot(tok, [v * 1e4 for v in lr], color=BLACK, lw=2.2)
    ax.set_ylim(0, peak * 1e4 * 1.45)
    ax.set_ylabel("Learning rate (\u00d71/10,000)")
    marks(ax, pct_axis=True)
    ax.set_xlabel(XLABEL)
    ax.annotate("warm-up", xy=(warm_end / 2, peak * 0.5e4), xytext=(0.45, peak * 0.35e4),
                va="center", arrowprops=dict(arrowstyle="->"))
    ax.text(BOUND / 2, peak * 1.07e4, "stable phase", ha="center", va="bottom")
    ax.text((BOUND + END) / 2, peak * 1.19e4, "decay", ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=1))
    p.skip(0.55)
    p.text(f"Stable and decay phases: for the first {BOUND_FRAC * 100:.0f}% of training the learning "
           f"rate stays high (stable phase). In the last {100 - BOUND_FRAC * 100:.0f}% it is lowered "
           f"step by step (decay phase).")
    p.text(f"Peak {peak}; last logged value {lr[-1]:.7f} ({final_pct:.0f}% of peak). Dashed lines: "
           f"session breaks.")
    cap = (f"The learning rate warmed up, held steady for the first {BOUND_FRAC * 100:.0f}% of training, "
           f"then fell to {final_pct:.0f}% of its peak in the last {100 - BOUND_FRAC * 100:.0f}%.")
    nums = (f"peak {peak}, reached at {warm_end:.3f} billion tokens; decay from {BOUND:.1f} billion; "
            f"final logged value {lr[-1]:.7f}.")
    register("fig3_lr_schedule", "What did the learning rate do?", cap, nums)
    p.save("fig3_lr_schedule", ALTS["fig3_lr_schedule"])


# ---------------------------------------------------------------- figures 4 and 5
FOOT_TF = ("T and F here are the full held-out sets, about half from religious websites that training "
           "mostly skipped. The registered Twi measure (T-clean) was not logged and is still to be scored.")
DIAG = "Cause under diagnosis; see the statistician's ruling."


def fig4():
    fr = [e["fraction"] for e in heldout]
    x = [f * END for f in fr]
    hv = manifest["meta"]["heldout_val_summary"]
    p = Page(14)
    p.title("Held-out loss: English kept improving; Twi and Fante loss rose in the last "
            f"{100 - BOUND_FRAC * 100:.0f}%")
    p.text("Held-out: text the model never trained on. Lower is better.")

    def point_label(ax, key, f, dx, dy, ha):
        ax.annotate(f"{held[f][key]:.3f}", (f * END, held[f][key]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="bottom" if dy > 0 else "top",
                    bbox=dict(fc="white", ec="none", pad=0.3), zorder=5)

    p.text("(a) English")
    p.skip(0.62)
    ax = p.axes(1.7, left=0.9)
    ax.plot(x, [e["EN"] for e in heldout], lw=1.8, ms=6, clip_on=False, **STYLE["EN"])
    point_label(ax, "EN", 0.1, 4, 6, "left")
    point_label(ax, "EN", 0.8, 0, 7, "center")
    point_label(ax, "EN", 1.0, -3, -9, "right")
    lo, hi = min(e["EN"] for e in heldout), max(e["EN"] for e in heldout)
    ax.set_ylim(lo - 0.34 * (hi - lo), hi + 0.22 * (hi - lo))
    ax.set_ylabel("Loss (nats/byte)\nlower is better")
    marks(ax, sessions_too=False, pct_axis=True)
    ax.text(BOUND - 0.05, hi - 0.15 * (hi - lo), "decay\nstarts", ha="right", va="top")
    p.skip(0.45)

    p.text("(b) Twi (T) and Fante (F)")
    p.skip(0.05)
    ax = p.axes(2.4, left=0.9)
    for k in ("T", "F"):
        ax.plot(x, [e[k] for e in heldout], lw=1.8, ms=6, clip_on=False, **STYLE[k])
    # the first Twi value sits well below its point, clear of the y axis and the line, with a leader
    ax.annotate(f"{held[0.1]['T']:.3f}", (0.1 * END, held[0.1]["T"]), xytext=(-12, -46),
                textcoords="offset points", ha="left", va="top", zorder=5,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkA=1, shrinkB=5))
    point_label(ax, "T", 0.8, 0, -8, "center")
    point_label(ax, "T", 1.0, 2, 9, "right")
    point_label(ax, "F", 0.1, 4, 6, "left")
    point_label(ax, "F", 0.8, 0, 8, "center")
    point_label(ax, "F", 1.0, 2, 9, "right")
    lo, hi = min(e["T"] for e in heldout), max(e["F"] for e in heldout)
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.14 * (hi - lo))
    ax.set_ylabel("Loss (nats/byte)\nlower is better")
    marks(ax, sessions_too=False)
    ax.set_xlabel(XLABEL)
    ax.text(1.5, held[0.5]["F"] + 0.037, "Fante (F)", ha="center", va="bottom")
    ax.text(1.35, held[0.5]["T"] - 0.022, "Twi (T)", ha="center", va="top")
    p.skip(0.55)
    p.text(DIAG, weight="bold")
    p.text(FOOT_TF)
    p.text(f"Small sets: {hv['T']['docs']} Twi and {hv['F']['docs']} source-labelled Fante documents. "
           "One training run; no confidence intervals were logged. The y axes do not start at zero.")
    p.text("Nats per byte: how surprised the model is, on average, by each byte of text it has never "
           "seen. A byte is about one letter. Lower is better.")
    cap = ("Loss on unseen English fell for the whole run. Loss on the unseen Twi and Fante sets fell "
           f"until about {BOUND_FRAC * 100:.0f}%, then rose during the final phase. The cause is being "
           "diagnosed. These Twi and Fante sets are not yet the registered measure.")
    nums = "; ".join(f"{NAME[k]} {held[0.1][k]:.3f} at 10%, {held[0.8][k]:.3f} at 80%, {held[1.0][k]:.3f} at 100%"
                     for k in ("EN", "T", "F")) + " (nats per byte)."
    tmin = min(fr, key=lambda f: held[f]["T"])
    fmin = min(fr, key=lambda f: held[f]["F"])
    register("fig4_heldout_loss", "Did the model get better on text it never saw?", cap, nums,
             f"Reading note: the lowest logged Twi value is at {tmin * 100:.0f}% and the lowest Fante value "
             f"at {fmin * 100:.0f}%, so both were already flat before the decay started.")
    p.save("fig4_heldout_loss", ALTS["fig4_heldout_loss"])


def fig5():
    change = {k: {f: (held[f][k] / held[BOUND_FRAC][k] - 1) * 100 for f in (0.7, 0.8, 0.9, 1.0)}
              for k in ("EN", "T", "F")}
    p = Page(11)
    p.title(f"What changed in the last {100 - BOUND_FRAC * 100:.0f}%?")
    p.text(f"Change in held-out loss compared with its value at {BOUND_FRAC * 100:.0f}% of training. "
           "Below zero is better (lower loss).")
    p.skip(0.1)
    ax = p.axes(3.0, left=0.88)
    ax.axvspan(BOUND_FRAC, 1.19, facecolor="none", edgecolor="#d4d4d4", hatch="//", lw=0, zorder=0)
    ax.axvline(BOUND_FRAC, color="black", lw=1.3)
    ax.axhline(0, color="black", lw=2.4)
    offset = {"EN": -0.008, "T": 0.0, "F": 0.008}
    for k, v in change.items():
        ax.plot([0.8, 0.9, 1.0], [v[0.8], v[0.9], v[1.0]], lw=2, ms=7, **STYLE[k])
        ax.plot([0.7 + offset[k]], [v[0.7]], ls="none", marker=STYLE[k]["marker"], ms=4, color=STYLE[k]["color"])
        ax.text(1.02, v[1.0], f"{NAME[k]}\n{v[1.0]:+.1f}%", ha="left", va="center", linespacing=1.1)
    ax.set_xlim(0.66, 1.19)
    ax.set_ylim(min(change["EN"].values()) - 1.6, max(change["F"].values()) + 1.8)
    ax.set_xticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["70%", "80%", "90%", "100%"])
    ax.set_xlabel("Point in training (% of tokens)")
    ax.set_ylabel(f"Change from {BOUND_FRAC * 100:.0f}% value (%)\nlower is better")
    ax.text(1.185, -0.3, "no change", ha="right", va="top", bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(0.81, ax.get_ylim()[1] - 0.2, "decay starts", ha="left", va="top",
            bbox=dict(fc="white", ec="none", pad=1))
    p.skip(0.55)
    p.text("Small marks at 70%: the run just before the decay. Circle: English; square: Twi; "
           "triangle: Fante (source-labelled held-out set).")
    p.text(DIAG, weight="bold")
    p.text(FOOT_TF)
    p.text("One training run; no confidence intervals were logged.")

    def mag(k):
        return abs(change[k][1.0])

    cap = (f"From {BOUND_FRAC * 100:.0f}% to the end, English loss fell by about {mag('EN'):.0f}%, while Twi "
           f"loss rose by about {mag('T'):.0f}% and Fante loss (source-labelled held-out set) by about "
           f"{mag('F'):.0f}%. Most of the rise came in the last tenth. Why is not yet known.")
    nums = "; ".join(f"{NAME[k]} {v[0.7]:+.1f}% at 70%, {v[0.9]:+.1f}% at 90%, {v[1.0]:+.1f}% at 100%"
                     for k, v in change.items()) + " relative to 80%."
    register("fig5_last_fifth", "What changed in the last 20%?", cap, nums)
    p.save("fig5_last_fifth", ALTS["fig5_last_fifth"])


# ---------------------------------------------------------------- figure 6
def fig6():
    rows = [("Pure Akan text", mix["register"]["akan_pure"]),
            ("Bilingual reference text", mix["register"]["bilingual_reference"]),
            ("Mixed Akan and English", mix["register"]["akan_mixed"]),
            ("Speech transcripts (waxal)", mix["source"]["waxal_aka"]),
            ("Religious (capped)", mix["religious"])]
    share = mix["akan_share_of_all_tokens"]
    top = max(max(v.values()) for _, v in rows) * 100
    p = Page(12)
    p.title("What did the model read before and during the final phase?")
    p.text(f"Share of the Akan tokens read in each phase. Stable: first {BOUND_FRAC * 100:.0f}% of "
           f"training. Decay: last {100 - BOUND_FRAC * 100:.0f}%.")
    p.legend(handles=[Patch(fc="white", ec="black", label="Stable phase"),
                          Patch(fc="#999999", ec="black", hatch="////", label="Decay phase")],
             ncol=2, handlelength=1.6, columnspacing=1.0)
    for label, v in rows:
        p.text(label, gap=0.02, weight="bold")
        ax = p.axes(0.46, left=0.12, right=0.12)
        for y, phase, style in ((1, "stable", dict(fc="white")), (0, "decay", dict(fc="#999999", hatch="////"))):
            ax.barh(y, v[phase] * 100, height=0.9, ec="black", **style)
            ax.text(v[phase] * 100 + 0.8, y, f"{v[phase] * 100:.1f}%  {phase}", va="center", ha="left")
        ax.set_xlim(0, top * 1.55)
        ax.set_ylim(-0.55, 1.55)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(False)
        p.skip(0.1)
    p.text(f"Akan is {share['stable'] * 100:.2f}% of all tokens in the stable phase and "
           f"{share['decay'] * 100:.2f}% in the decay phase. Rows are overlapping views of the same data, "
           "not parts adding to 100%.")
    p.text(f"From {BOUND_FRAC * 100:.0f}% the Akan part of the data moves toward pure Akan text.")
    p.text("These are the planned values rebuilt from the data loader, not counts measured during the run.")
    r = mix["register"]
    cap = ("In the final phase the Akan data moved strongly toward pure Akan text: from"
           f"{r['akan_pure']['stable'] * 100:.0f}% to {r['akan_pure']['decay'] * 100:.0f}% of the Akan read. "
           f"Bilingual reference text fell from {r['bilingual_reference']['stable'] * 100:.0f}% to "
           f"{r['bilingual_reference']['decay'] * 100:.0f}%. The total amount of Akan stayed the same.")
    nums = "; ".join(f"{n}: {v['stable'] * 100:.1f}% then {v['decay'] * 100:.1f}%" for n, v in rows) + "."
    register("fig6_data_mix", "What did the model read before and during the final phase?", cap, nums)
    p.save("fig6_data_mix", ALTS["fig6_data_mix"])


# ---------------------------------------------------------------- figure 7
PURE_SOURCES = {"waxal_aka", "moe_curriculum", "ghananlp_parallel_twi", "wikipedia_tw"}


def group_of(name):
    lang, source, register_, _variety, _tier, relig = name.split(".")[:6]
    if lang == "en":
        return "english" if source.startswith("c_fineweb_edu") else None
    if relig == "rel":
        return "religious"
    if register_ == "akan_pure" and source in PURE_SOURCES:
        return "pure"
    return "other"


def fig7():
    table = manifest["meta"]["data"]["epoch_table"]
    names = list(steps[-1]["epochs"])
    groups = {g: [n for n in names if group_of(n) == g] for g in ("pure", "other", "religious", "english")}
    assert all(groups.values())
    weight = {n: table[n]["kept_windows"] for n in names}

    def series(g):
        total = sum(weight[n] for n in groups[g])
        return [sum(e["epochs"][n] * weight[n] for n in groups[g]) / total for e in steps]

    data = {g: series(g) for g in groups}
    i_bound = max(i for i, t in enumerate(tok) if t <= BOUND)
    speed = {g: (v[i_bound] / tok[i_bound], (v[-1] - v[i_bound]) / (tok[-1] - tok[i_bound])) for g, v in data.items()}
    assert speed["pure"][1] > speed["pure"][0], "caption says pure sources were read faster; data disagree"
    akan = [n for n in names if n.startswith("akan.")]
    akan_total = sum(weight[n] for n in akan)
    in_range = sum(weight[n] for n in akan if 10 <= steps[-1]["epochs"][n] <= 16.5) / akan_total
    top = max(steps[-1]["epochs"][n] for n in akan)
    cap_main = recipe["akan"]["epoch_cap"]
    cap_wiki = recipe["akan"]["s1a_source_epoch_cap"]["wikipedia_tw"]
    cap_rel = recipe["akan"]["religious_epoch_cap"]

    spec = {"pure": ("Pure Akan, main sources", dict(color=BLUE, ls="-", marker="o")),
            "other": ("Other non-religious Akan", dict(color=ORANGE, ls="--", marker="s")),
            "religious": ("Religious Akan", dict(color=BLACK, ls=":", marker="^")),
            "english": ("English (FineWeb-Edu)", dict(color=GREEN, ls="-.", marker="D"))}
    p = Page(11)
    p.title("How many times was each Akan source read?")
    p.text("Average number of times each group's text had been read, up to that point of training.")
    handles = [plt.Line2D([], [], lw=1.8, ms=6, label=f"{lab}: {data[g][-1]:.1f}", **st)
               for g, (lab, st) in spec.items()]
    p.legend(handles=handles, handlelength=2.6, title="Group: times read at the end",
             title_fontsize=FS, alignment="left")
    p.skip(0.3)
    ax = p.axes(2.9, left=0.62)
    for i, (g, (_lab, st)) in enumerate(spec.items()):
        ax.plot(tok, data[g], lw=1.8, ms=6, markevery=(150 + i * 90, 450), **st)
    ax.axhline(cap_main, color=GREY, lw=1.2, ls=(0, (8, 2)))
    ax.text(0.05, cap_main + 0.3, f"registered cap\nper source ({cap_main})", ha="left", va="bottom")
    ax.set_ylim(0, 19)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("Times read")
    marks(ax, session_labels=True)
    ax.set_xlabel(XLABEL)
    p.skip(0.55)
    p.text("Solid vertical line and hatching: decay phase. Dashed vertical lines: session breaks.")
    p.text(f"Lines are group averages weighted by pool size. Some single strata reach 17 to {top:.1f} "
           f"through the permitted per-window overshoot. Twi Wikipedia has its own cap of {cap_wiki}; "
           f"religious strata a cap of {cap_rel}.")
    p.text("This shows what was repeated, not whether repetition caused the loss rise.", weight="bold")
    cap = (f"Most Akan text was read 10 to {cap_main} times, while English (FineWeb-Edu) was read less "
           "than once. The pure Akan sources were read faster in the final phase than before. This shows "
           "what was repeated, not whether repetition caused the loss rise.")
    assert data["english"][-1] < 1 and in_range > 0.5
    nums = "; ".join(f"{spec[g][0]} {data[g][-1]:.1f} times" for g in spec) + \
           (f". {in_range * 100:.0f}% of the Akan pool was read 10 to 16 times. Pure sources: "
            f"{speed['pure'][0]:.1f} reads per billion tokens before the decay, {speed['pure'][1]:.1f} during it.")
    register("fig7_repetition", "How many times was each Akan source read?", cap, nums,
             "Caption differs from the plan: the plan said English was read about once; FineWeb-Edu was read "
             "well under once.")
    p.save("fig7_repetition", ALTS["fig7_repetition"])


def readme():
    used = {
        "fig1_smooth_run": SESSION_FILES + [MANIFEST, CFG_MAIN, CFG_RECIPE],
        "fig2_lr_choice": [DECISION] + LR_FILES + [CFG_MAIN],
        "fig3_lr_schedule": SESSION_FILES + [MANIFEST, CFG_MAIN, CFG_RECIPE],
        "fig4_heldout_loss": SESSION_FILES + [MANIFEST, CFG_MAIN, CFG_RECIPE],
        "fig5_last_fifth": SESSION_FILES + [CFG_RECIPE],
        "fig6_data_mix": [MIX, CFG_RECIPE],
        "fig7_repetition": SESSION_FILES + [MANIFEST, CFG_MAIN, CFG_RECIPE],
    }
    out = ["# Internal figures, 138M main run d138-main-a", "",
           "Internal, descriptive, not for the paper. Training log, not a reported result.",
           "Spec: `rfcs/FIGURE_PLAN_138M.md`, figures 1 to 7. Script: `make_internal_figures.py`",
           "Run from the repo root, with PYTHONUTF8=1:", "",
           "    uv run --no-project --with matplotlib --with pyyaml python paper/figures/internal/make_internal_figures.py",
           "",
           "This file is generated by the script.", ""]
    for i, (name, files) in enumerate(used.items(), 1):
        out += [f"## Figure {i}: {name}.png / {name}.svg", "",
                f"Question: {QUESTIONS[name]}", "", f"Caption: {CAPTIONS[name]}", "",
                f"Alt text: {ALTS[name]}", ""]
        if TITLES_OUT[name]:
            out += [TITLES_OUT[name], ""]
        out += ["Inputs: " + ", ".join(f"`{p.name}`" for p in files), ""]
    out += ["## Input files and sha256", "", "| File | sha256 |", "|---|---|"]
    out += [f"| `{rel(p)}` | `{HASH[p]}` |" for p in INPUTS]
    (OUT / "README.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    for p in INPUTS:
        print(f"source sha256: {HASH[p]}  {rel(p)}")
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
    readme()
    print("done")
