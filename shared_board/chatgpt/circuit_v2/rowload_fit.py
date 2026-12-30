"""Independent public replication without the optical and language parents.

Use an empty, ordinary private directory outside Git. No project model needed.
Run the examination in a separate process. Never commit the working directory.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import dovetail_train as dt
from dovetail_cases import deck, lock, SALT
from dovetail_sense import targets
from dovetail_cell import SITES, FEATURE, C, N, A, VAL
from book_train import signature, store

MODES = ("both", "local")
SOURCES = ("rowload_fit", "dovetail_train", "dovetail_cell", "dovetail_sense",
           "dovetail_cases", "doorway_cell", "doorway_cases", "book_train")


def setup():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if os.name == "nt":
        import ctypes as c
        # A low-priority local job. No changes to other processes.
        c.windll.kernel32.SetPriorityClass(c.windll.kernel32.GetCurrentProcess(), 0x4000)


def ordinary(root, create=False):
    p = root.absolute()
    if ".." in p.parts or str(p).startswith("\\\\"):
        raise ValueError("use an ordinary local directory")
    for part in (*reversed(p.parents), p):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if not create:
                raise
            part.mkdir()
            info = part.lstat()
        if (getattr(info, "st_file_attributes", 0) & (1024|4096|262144|4194304)
                or part.is_symlink() or not part.is_dir() or (part / ".git").exists()):
            raise ValueError("external work area must contain no redirections and be outside Git")
    return p


def check_room(root, start):
    if shutil.disk_usage(root).free <= 17 * 2**30:
        raise RuntimeError("free space below experiment floor")
    if time.monotonic() - start > 5400:
        raise RuntimeError("local fit time limit exceeded")


def glyphs(rows):
    """Encode only the visible synthetic strings. No targets or indices as features."""
    depth = max(len(r["texts"]) for r in rows)
    x = torch.zeros(len(rows), depth, SITES, FEATURE)
    a = x.numpy()
    for j, r in enumerate(rows):
        entries = r["texts"]
        for t, line in enumerate(entries, depth-len(entries)):
            assert line.isascii()
            spans = list(re.finditer("[a-zA-Z]+", line))
            assert 0 < len(spans) <= SITES
            for site, span in enumerate(spans):
                b = a[j, t, site, 2*C:]
                word = span.group()
                y = [ord(s)-97 for s in word.lower()[:N-1]] + [A-1] * N
                for k in range(N):
                    b[k*A+y[k]] = 1.
                b[-3:] = (int(word[0].isupper()), min(12, len(word))/12,
                          float(span.end() < len(line) and line[span.end()] in ".?!"))
    assert FEATURE == VAL+2*C == 320 and not x[..., :2*C].count_nonzero()
    return x


def config(i, x):
    assert lock() == dt.LOCK
    return dict(study="rowload", seed=i, course=dt.LOCK,
                steps=dt.STEPS, batch=dt.BATCH, lr=dt.RATE, decay=dt.L2, clip=1,
                initialization=SALT+811*i, schedule=SALT+313*i,
                engine=str(torch.__version__), input_hash=dt.digest_array(x),
                count=dt.vector(dt.initial("both", i)).numel(),
                code={n: dt.digest(HERE / (n+".py")) for n in SOURCES})


def parse(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("work", type=Path, help="dedicated empty private directory outside any Git checkout")
    p.add_argument("--seeds", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    return p


def train(root, seeds, modes):
    root = ordinary(root, True)
    start = time.monotonic()
    check_room(root, start)
    rows = deck("course")
    x = glyphs(rows)
    truth = targets(rows)
    assert torch.equal(glyphs([{**d, "task": -1, "answer": "xxxx"} for d in rows[:8]]), x[:8])
    print("Glyph only", tuple(x.shape), dt.digest_array(x), flush=True)
    # Wrap index access so long runs check capacity without changing the trainer.
    class CheckedIndices:
        def __init__(self, ix):
            self.ix = ix

        def __getitem__(self, j):
            if j % 64 == 0:
                check_room(root, start)
            return self.ix[j]

        def __getattr__(self, key):
            return getattr(self.ix, key)
    for i in seeds:
        base = ordinary(root / ("seed%d" % i), True)
        cfg = config(i, x)
        path = base / "settings.json"
        if path.exists():
            assert json.loads(path.read_bytes()) == cfg
        else:
            store(path, cfg)
        for mode in modes:
            start = time.monotonic()
            ordinary(base / mode, True)
            check_room(root, start)
            dt.train(base, mode, i, x, truth, signature(cfg), CheckedIndices(dt.ordering(i)))
            net, proof = dt.restore(base, mode, i, signature(cfg))
            assert proof["through"] == 110 and proof["schedule"] == dt.digest_array(dt.ordering(i))
            assert cfg["input_hash"] == dt.digest_array(x)
            check_room(root, start)
            print("Verified", i, mode, proof["weights"], round(proof["seconds"], 2), flush=True)


if __name__ == "__main__":
    opt = parse(__doc__).parse_args()
    setup()
    train(opt.work, opt.seeds, opt.modes)
