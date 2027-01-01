"""Fill README.template.md from the generated card numbers -> README.md. Stops on any unknown or unused key."""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
NUMBERS = HERE.parents[1] / "eval_vault" / "outbox_r6" / "chat_card_numbers.json"

raw = NUMBERS.read_bytes()
nums = json.loads(raw)
display = {**{k: v for k, v in nums["values"].items() if isinstance(v, str)}, **nums["display"]}
display["canonical_sha256"] = nums["canonical"]["sha256"]
tpl = (HERE / "README.template.md").read_text(encoding="utf-8")
keys = set(re.findall(r"\{\{([^}]+)\}\}", tpl))
missing = sorted(k for k in keys if k not in display)
if missing:
    sys.exit(f"unknown keys: {missing}")
out = re.sub(r"\{\{([^}]+)\}\}", lambda m: str(display[m.group(1)]), tpl)
(HERE / "README.md").write_text(out, encoding="utf-8", newline="\n")
print("numbers file sha256", hashlib.sha256(raw).hexdigest())
print("README.md sha256", hashlib.sha256(out.encode()).hexdigest(), "keys", len(keys))
