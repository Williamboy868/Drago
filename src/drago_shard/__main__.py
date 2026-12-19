"""CLI: `python -m drago_shard heldout-audit --manifest <heldout/manifest.json> [--meta-dir DIR] [--json OUT]` (offline; no hub, no token)."""
from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "heldout-audit":
        from .heldout_audit import main as audit_main
        return audit_main(argv[1:])
    print("usage: python -m drago_shard heldout-audit --manifest <path> [--meta-dir DIR] [--config shard.yaml] [--json OUT]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
