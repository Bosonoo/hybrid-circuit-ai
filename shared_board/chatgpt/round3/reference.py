"""Read the unchanged public world generator, pinned, outside the training module.

Input is either a local read-only directory with the four public files
(named .source or .py), or the Git object database with the pinned revision.
No calls to the network. Execute only source that matches the pinned blobs.
"""
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import types

import numpy

COMMIT = "48fda5cece46f08a745b438f975d94fcc64514dc"
BENCH = "hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench"
BLOBS = {
    "talk_world": "6d5931e959529903e3ca59875f89c8833e65cb58",
    "desk_world": "4ffb94a4905f6e1f3fe9014031e7d2c0adf985fa",
    "desk_world2": "660a0af7c275d7d97b3746bf4f110ed5c043fa7a",
    "desk_world4": "6178dff15691aae72452b3acfd40fe21c3e8f1a9",
}
DATA = Path(os.environ.get("CIRCUIT_WORK", Path.home() / "Documents/data/chatgpt-v1/round3"))
ROOT = Path(os.environ.get("REFERENCE_WORLD", DATA / "reference"))


def source(stem):
    for suffix in (".source", ".py"):
        path = ROOT / (stem + suffix)
        if path.is_file():
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            break
    else:
        raw = subprocess.check_output(["git", "show", f"{COMMIT}:{BENCH}/{stem}.py"])
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != BLOBS[stem]:
        raise ValueError(f"Source mismatch for {stem}")
    return raw


def generator():
    # desk_world4 just creates a fresh desk_world2 with three switches.
    # Check the wrapper as well. Keep all original files read-only.
    code = {s: source(s) for s in BLOBS}
    modules = {}
    for name in ("talk_world", "desk_world", "desk_world2"):
        m = types.ModuleType(name)
        m.__file__ = str(ROOT / f"{name}.py")
        before = sys.path[:]
        sys.modules[name] = m
        try:
            exec(compile(code[name], m.__file__, "exec"), vars(m))
        finally:
            sys.path[:] = before
        modules[name] = m
    dw = modules["desk_world2"]
    dw.SAY_FIRST = dw.SAY_LEGS = dw.PATHS = True
    return dw


def mixed(seed=797231, size=64, turns=40, practice=False):
    dw = generator()
    rng = random.Random(seed)
    panel = []
    for _ in range(size):
        world = dw.Session(rng, turns, practice=practice)
        rows = []
        for q, a, skill, kind, known, changes, gap in world.run():
            if kind == "draw":
                key = "memory" if skill == "picture" else ("path" if " path " in q else "named")
            elif kind == "ask":
                key = skill if known else "unknown"
            else:
                key = kind
            rows.append((q, a, key, gap if kind == "ask" and known else 0))
        panel.append(rows)
    return panel
