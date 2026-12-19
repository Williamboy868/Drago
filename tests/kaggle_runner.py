"""Runs the code cells of a Kaggle notebook the way Kaggle does, in a clean interpreter: the repo's src is REMOVED from sys.path (the code under test comes only from the bundles the notebook
unpacks from its inputs), `kaggle_secrets` and `huggingface_hub` are fakes, pip / nvidia-smi / DNS are stubbed. Config JSON in argv[1]. Exit 0 = every cell ran; the traceback otherwise."""
import json
import os
import shutil
import socket
import subprocess
import sys
import traceback
import types
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
forbid = os.path.normcase(os.path.abspath(cfg["forbid_src"]))
sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != forbid]
sys.path.insert(0, cfg["fake_dir"])
os.environ["FAKE_HUB_DIR"] = cfg["hub"]
os.environ.pop("PYTHONPATH", None)
import importlib.util  # noqa: E402
for m in ("drago_shard", "drago_train", "drago_data", "drago_model"):
    assert importlib.util.find_spec(m) is None, f"{m} is importable before the notebook unpacked its bundle: the test would not prove anything"

ks = types.ModuleType("kaggle_secrets")
ks.UserSecretsClient = type("UserSecretsClient", (), {"get_secret": lambda self, name: "fake-secret"})
sys.modules["kaggle_secrets"] = ks
socket.gethostbyname = lambda host: "127.0.0.1"
_real_run, _real_which = subprocess.run, shutil.which


def run(args, *a, **k):
    if isinstance(args, (list, tuple)) and args and str(args[0]) == "nvidia-smi":
        return subprocess.CompletedProcess(args, 0, stdout="GPU 0: Tesla T4 (fake)\nGPU 1: Tesla T4 (fake)\n", stderr="")
    if isinstance(args, (list, tuple)) and "pip" in [str(x) for x in args] and "install" in [str(x) for x in args]:
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
    return _real_run(args, *a, **k)


subprocess.run = run
shutil.which = lambda n, *a, **k: "nvidia-smi" if n == "nvidia-smi" else _real_which(n, *a, **k)

nb = json.loads(Path(cfg["nb"]).read_text(encoding="utf-8"))
ns: dict = {"__name__": "__main__"}
repl = sorted(cfg["paths"].items(), key=lambda kv: -len(kv[0]))
import ast  # noqa: E402
import hashlib  # noqa: E402


def rewrite_embedded(src: str) -> str:
    """The notebook checks the sha256 of its embedded modules. First prove the UNMODIFIED embedded sources match their declared shas; then (paths below are rewritten for this machine inside them
    too) declare the shas of the rewritten sources, so the check still runs and still guards the cell."""
    tree = ast.parse(src)
    lit = {t.targets[0].id: ast.literal_eval(t.value) for t in tree.body if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name) and t.targets[0].id in ("EMBEDDED", "EMBEDDED_SHA256")}
    if "EMBEDDED_SHA256" not in lit:
        return src
    for n, s in lit["EMBEDDED"].items():
        assert hashlib.sha256(s.encode("utf-8")).hexdigest() == lit["EMBEDDED_SHA256"][n], f"embedded {n} does not match its declared sha256"
    return src


for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
    src = "".join(cell["source"])
    pre = src
    rewrite_embedded(src)
    for a, b in repl:
        src = src.replace(a, b)
    if "EMBEDDED_SHA256 =" in src:
        t2 = ast.parse(src)
        emb = next(ast.literal_eval(t.value) for t in t2.body if isinstance(t, ast.Assign) and t.targets[0].id == "EMBEDDED")
        old_sha = next(ast.get_source_segment(src, t.value) for t in t2.body if isinstance(t, ast.Assign) and t.targets[0].id == "EMBEDDED_SHA256")
        src = src.replace(old_sha, repr({n: hashlib.sha256(s.encode("utf-8")).hexdigest() for n, s in emb.items()}))
    src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
    print(f"##### cell {i}", flush=True)
    try:
        exec(compile(src, f"cell{i}", "exec"), ns)
    except BaseException:
        traceback.print_exc()
        print(f"##### cell {i} RAISED", flush=True)
        sys.exit(1)
    for hook in cfg.get("hooks", []):
        if hook["after_contains"] in src:
            for rel, text in hook.get("write", {}).items():
                p = Path(rel)
                p.write_text(text, encoding="utf-8", newline="\n")
            if hook.get("patch") == "chain_env":
                ce = ns["chain_env"]
                real = ce.KaggleEnv._drago

                def drago(self, bundle, *args, check=True, capture=False, _fd=cfg["fake_dir"]):
                    env = {**os.environ, "PYTHONPATH": str(self.root[bundle] / "src") + os.pathsep + _fd}
                    return subprocess.run([sys.executable, "-m", "drago_train", *map(str, args)], env=env, cwd=str(self.root[bundle]), check=check, capture_output=capture, text=True)

                def run_train(self, bundle, spec, ctx):
                    print("TEST_RUN_TRAIN " + json.dumps({"bundle": bundle, "run": spec["run"], "args": [str(x) for x in self._args(bundle, spec, ctx)],
                                                         "bundle_sha": self.sha[bundle]}), flush=True)
                    raise ns["chain"].Halt("TEST STOP: training would start here", "time")
                ce.KaggleEnv._drago, ce.KaggleEnv.run_train = drago, run_train
print("##### ALL CELLS RAN", flush=True)
