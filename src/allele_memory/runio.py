"""Run directories with immutable config snapshots and atomic completion.

Every production command writes into results/.partial_<run_id>/ and, only when
all outputs exist, writes COMPLETE.json and renames the directory to
results/<run_id>/. A directory without COMPLETE.json is never a finished run.
run_id = <config name>_<UTC timestamp>_<config hash>. A new run with the same
config hash as an existing complete run is refused unless force_new is given.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import socket
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


def load_toml(path) -> dict:
    try:
        import tomllib  # Python >= 3.11
    except ModuleNotFoundError:  # Python 3.9/3.10
        import tomli as tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def src_tree_hash() -> str:
    """SHA256 over the package source files (the project is not a git repository)."""
    h = hashlib.sha256()
    pkg = Path(__file__).resolve().parent
    for p in sorted(pkg.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def environment_info() -> dict:
    import matplotlib
    import numpy
    import scipy
    info = {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "src_sha256": src_tree_hash(),
        "argv": sys.argv,
        "threads": {k: os.environ.get(k) for k in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    slurm = {k: v for k, v in os.environ.items()
             if k in ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_NODELIST",
                      "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_JOB_PARTITION")}
    info["slurm"] = slurm or None
    return info


def _atomic_write_bytes(path: Path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def complete_runs(name: str | None = None) -> list[dict]:
    out = []
    if not RESULTS_DIR.exists():
        return out
    for d in sorted(RESULTS_DIR.iterdir()):
        marker = d / "COMPLETE.json"
        if d.is_dir() and not d.name.startswith(".") and marker.exists():
            meta = json.loads(marker.read_text())
            if name is None or meta.get("name") == name:
                meta["path"] = str(d)
                out.append(meta)
    return out


def partial_runs() -> list[Path]:
    if not RESULTS_DIR.exists():
        return []
    return sorted(p for p in RESULTS_DIR.glob(".partial_*") if p.is_dir())


class Run:
    """A run directory under construction."""

    def __init__(self, name: str, cfg: dict, config_path=None, force_new=False, reason=None,
                 resume_dir=None):
        self.name = name
        self.cfg = cfg
        self.hash = config_hash(cfg)
        if resume_dir is not None:
            self.dir = Path(resume_dir)
            meta = json.loads((self.dir / "run_meta.json").read_text())
            if meta["config_hash"] != self.hash:
                raise RuntimeError("config changed since the partial run started; refusing to resume")
            self.run_id = meta["run_id"]
            self.started = meta["started_utc"]
            return
        dup = [r for r in complete_runs(name) if r.get("config_hash") == self.hash]
        if dup and not force_new:
            raise RuntimeError(
                f"a complete run with identical config already exists: {dup[-1]['path']}\n"
                "Re-plot from it, or pass --force-new --reason '...' to recompute.")
        now = dt.datetime.now(dt.timezone.utc)
        self.started = now.isoformat(timespec="seconds")
        self.run_id = f"{name}_{now.strftime('%Y%m%dT%H%M%SZ')}_{self.hash}"
        RESULTS_DIR.mkdir(exist_ok=True)
        self.dir = RESULTS_DIR / f".partial_{self.run_id}"
        self.dir.mkdir()
        if config_path is not None:
            _atomic_write_bytes(self.dir / "config.toml", Path(config_path).read_bytes())
        self.write_json("params.json", cfg)
        self.write_json("versions.json", environment_info())
        self.write_json("run_meta.json", {"run_id": self.run_id, "name": name,
                                          "config_hash": self.hash, "started_utc": self.started,
                                          "force_new": bool(force_new), "reason": reason,
                                          "config_path": str(config_path) if config_path else None})

    def path(self, fname: str) -> Path:
        return self.dir / fname

    def write_json(self, fname: str, obj):
        _atomic_write_bytes(self.path(fname), json.dumps(obj, indent=2, default=_jsonable).encode())

    def write_csv(self, fname: str, rows: list[dict]):
        if not rows:
            raise ValueError(f"no rows for {fname}")
        cols = list(rows[0].keys())
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
        _atomic_write_bytes(self.path(fname), buf.getvalue().encode())

    def write_npz(self, fname: str, **arrays):
        import numpy as np
        tmp = self.path(fname + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, self.path(fname))

    def finalize(self, summary: dict, runtime_seconds: float) -> Path:
        self.write_json("runtime.json", {"started_utc": self.started,
                                         "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                         "wall_seconds": runtime_seconds})
        files = sorted(p for p in self.dir.iterdir() if p.is_file())
        complete = {"run_id": self.run_id, "name": self.name, "config_hash": self.hash,
                    "summary": summary,
                    "files": {p.name: sha256_file(p) for p in files}}
        self.write_json("COMPLETE.json", complete)
        final = RESULTS_DIR / self.run_id
        os.rename(self.dir, final)
        self.dir = final
        return final


def _fmt(v):
    """Plain CSV text: shortest round-trip repr for floats, no numpy type names."""
    try:
        import numpy as np
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
    except ImportError:
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        return repr(float(v))
    return v


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)
