"""Word-level English share for the register-control metrics (RFC-0002 section 4.11: r_ref, r_cs, M-PURE, M-CS, M-CTRL).

Owner: evaluation-statistician. Scoring code only: it never loads a model. Framework-neutral: it takes generated or reference TEXT.
The detector IS the pipeline's detector (src/drago_data/register.py + configs/data/register.yaml and its word lists), imported read-only, so
the metric uses the same definition as the training-side register tags. The detector version is the SHA-256 over those files; it is pinned
in register_detector.lock.json and checked on load (a changed file means a new detector version and re-computed reference rates).

Usage (repo root):  python -I -X utf8 eval_vault/graders/register_metric.py --lock        (write the lock file; statistician only)
                    python -I -X utf8 eval_vault/graders/register_metric.py file.jsonl --field text
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path(__file__).with_name("register_detector.lock.json")
FILES = ["src/drago_data/register.py", "configs/data/register.yaml", "configs/data/en_common_words.txt", "configs/data/en_freq.tsv",
         "configs/data/akan_en_homographs.txt", "configs/data/akan_en_homographs.auto.tsv", "configs/data/bilingual_reference.tsv"]
sys.path.insert(0, str(ROOT / "src"))
from drago_data.register import RegisterClassifier, count_words  # noqa: E402

_D3 = re.compile(r"(?<=[^\W\d_])3|3(?=[^\W\d_])")


def detector_hashes() -> dict[str, str]:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


def detector_version(h: dict[str, str] | None = None) -> str:
    h = h or detector_hashes()
    return hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:16]


def load(check_lock: bool = True) -> RegisterClassifier:
    if check_lock:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        now = detector_hashes()
        changed = [f for f in FILES if lock["files"].get(f) != now[f]]
        if changed:
            raise RuntimeError(f"register detector files changed since the lock ({changed}): new detector version, recompute r_ref / r_cs")
    return RegisterClassifier()


def map_digit3(text: str) -> str:
    """Sensitivity variant only: digit 3 written for e-open inside a word ('s3', 'ey3') -> the Akan letter."""
    return _D3.sub("ɛ", text)


def word_flags(rc: RegisterClassifier, text: str) -> list[bool]:
    return [rc.is_english(t) for t in count_words(text)]


def rates(rc: RegisterClassifier, texts: list[str], digit3: bool = False) -> dict[str, float]:
    """Corpus-level rates over a list of texts (one continuation or one reference doc each).
    en_rate            = English words / all letter words, pooled over texts (PRIMARY: this is the rate in M-PURE, M-CS, r_ref, r_cs)
    en_rate_macro      = mean of per-text shares (texts with 0 words skipped)
    switch_per_100     = language switch points (adjacent words whose English flag differs) per 100 words, pooled
    share_en_dominant  = share of texts with en_word_share > 0.60 (collapse to English)
    share_pure         = share of texts with en_word_share <= 0.05
    """
    en = n = sw = dom = pure = k = 0
    macro = 0.0
    for t in texts:
        if digit3:
            t = map_digit3(t)
        fl = word_flags(rc, t)
        if not fl:
            continue
        k += 1
        e = sum(fl)
        en += e
        n += len(fl)
        sw += sum(1 for a, b in zip(fl, fl[1:]) if a != b)
        s = e / len(fl)
        macro += s
        dom += s > 0.60
        pure += s <= 0.05
    return {"n_texts": k, "n_words": n, "en_rate": en / n if n else 0.0, "en_rate_macro": macro / k if k else 0.0,
            "switch_per_100": 100.0 * sw / n if n else 0.0, "share_en_dominant": dom / k if k else 0.0, "share_pure": pure / k if k else 0.0}


if __name__ == "__main__":
    if "--lock" in sys.argv:
        h = detector_hashes()
        with open(LOCK, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"detector_version": detector_version(h), "files": h}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("locked", detector_version(h))
    else:
        field = sys.argv[sys.argv.index("--field") + 1] if "--field" in sys.argv else "text"
        rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
        print(json.dumps(rates(load(), [r[field] for r in rows]), indent=1))
