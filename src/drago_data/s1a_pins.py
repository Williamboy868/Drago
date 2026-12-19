"""`python -m drago_data.s1a_pins [--write]`: print (or write into configs/data/pipeline_s1a.yaml) the sha256 pins of the shared s1 configs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from .s1a import PIPELINE_FILE, config_fingerprints


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    fp = config_fingerprints(root)
    if "--write" in argv:
        p = root / "configs" / "data" / PIPELINE_FILE
        txt = p.read_text(encoding="utf-8")
        body = "  pinned_config_sha256:\n" + "".join(f"    {k}: {v}\n" for k, v in sorted(fp.items()))
        txt = re.sub(r"  pinned_config_sha256:.*?(?=\Z)", lambda m: body, txt, flags=re.S)
        p.write_text(txt, encoding="utf-8")
    print(json.dumps(fp, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
