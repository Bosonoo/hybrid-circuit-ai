"""Run the prospective 3 x 3 x 2 x 2 table experiment on one CPU core.

Only the 300 and 115 training/monitor panels are used here. The held panel
is examined after all 36 jobs finish. Each stage is hash chained and retains
the optimizer and RNG. Only use a dedicated, private, trusted local scratch root.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import grover_run as base
import factortable_cases as fc

MAX_SECONDS = 17*3600
MIN_SPACE = 17*2**30
MAX_STORED = 2**30


def setup():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if os.name == "nt":
        import ctypes
        win = ctypes.WinDLL("kernel32", use_last_error=True)
        win.GetCurrentProcess.restype = ctypes.c_void_p
        win.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        win.GetPriorityClass.argtypes = (ctypes.c_void_p,)
        handle = win.GetCurrentProcess()
        if not win.SetPriorityClass(handle, 0x4000) or win.GetPriorityClass(handle) != 0x4000:
            raise ctypes.WinError(ctypes.get_last_error())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def access(p, create=False, directory=True):
    p = p.absolute()
    assert ".." not in p.parts and not str(p).startswith("\\\\")
    for part in (*reversed(p.parents), p):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if not create or not directory:
                raise
            part.mkdir()
            info = part.lstat()
        if part.is_symlink() or getattr(info, "st_file_attributes", 0) & (1024|4096|262144|4194304):
            raise ValueError("redirected or offline path")
        if part != p or directory:
            if not part.is_dir() or (part/".git").exists():
                raise ValueError("scratch area must be outside Git")
        elif not part.is_file():
            raise ValueError("not a regular checkpoint")
    return p


def data(table, arm, final=False):
    panels = fc.decks(table, arm, final)
    x = [torch.tensor([[a+1, b+24, 47] for a, b, _ in s]) for s in panels]
    y = [torch.tensor([v for _, _, v in s]) for s in panels]
    return x, y


def make(job):
    table, seed, arm = job
    torch.manual_seed(seed)
    net = base.Small()
    decay = 0. if arm.endswith("0") else .2
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=decay, foreach=False)
    xs, ys = data(table, arm)
    cfg = dict(table=table, seed=seed, arm=arm, adamw_decay=decay, lr=.003,
               batch=300, clip=1., steps=32000, torch=str(torch.__version__),
               parameters=sum(v.numel() for v in net.parameters()), live=128,
               init=base.digest(net.state_dict()), inputs=base.digest(xs), labels=base.digest(ys),
               scripts={k: fc.filehash(HERE/(k+".py")) for k in (
                   "factortable_cases", "factortable_train", "grover_run",
                   "grover_cases", "book_cell", "book_scan")})
    assert cfg["parameters"] == 22144
    return cfg, net, opt, xs, ys


def file(root, step):
    return root / ("save_%05d.pt" % step)


def snapshot(net, opt):
    return dict(net=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state())


def restore(root, step, cfg, net, opt):
    pt = access(file(root, step), directory=False)
    ref = access(pt.with_suffix(".json"), directory=False)
    doc = base.read(ref)
    assert fc.filehash(pt) == doc["file"]
    assert doc["step"] == step and doc["cfg"] == fc.signature(cfg)
    state = torch.load(pt, map_location="cpu", weights_only=True)
    assert base.digest(state) == doc["state"]
    net.load_state_dict(state["net"])
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng"])
    assert base.digest(snapshot(net, opt)) == doc["state"]
    assert base.digest(net.state_dict()) == doc["model"]
    return doc


def chain(path):
    prev = ""
    docs = []
    for j in fc.SAVES:
        p = file(path, j).with_suffix(".json")
        try:
            access(p, directory=False)
        except FileNotFoundError:
            continue
        z = base.read(p)
        if z["prev"] != prev or z["step"] != j or fc.SAVES[len(docs)] != j:
            raise ValueError("invalid chain")
        assert z["file"] == fc.filehash(access(file(path, j), directory=False))
        docs.append(z)
        prev = fc.filehash(p)
    return docs, prev


def record(net, xs, ys, step, peak, floor):
    z = base.test(net, xs, ys, step)
    # Store all top decisions, scores, and a digest for every 25th update.
    # No reserved example is used in checkpoint selection.
    return dict(**z, peak=peak, floor=floor)


def ten(net, opt, xs, ys):
    seq = []
    for j in range(101, 111):
        score = base.step(net, opt, xs[0], ys[0])
        seq.append((j, score, base.digest(snapshot(net, opt))))
    return fc.signature(seq)


def guard(root, before, start):
    seconds = before + time.monotonic() - start
    if seconds > MAX_SECONDS:
        raise RuntimeError("17 hour training limit")
    if shutil.disk_usage(root).free <= MIN_SPACE:
        raise RuntimeError("17 GiB free-space safeguard")
    return seconds


def cost(root):
    elapsed = 0.
    space = 0
    for job in fc.order():
        p = root/fc.name(*job)
        try:
            access(p)
        except FileNotFoundError:
            continue
        parts, _ = chain(p)
        elapsed += sum(q["seconds"] for q in parts)
        for f in p.iterdir():
            space += f.lstat().st_size
    if space > MAX_STORED - 12*2**20:
        raise RuntimeError("study size limit")
    return elapsed


def run(root, job, target, spent, start):
    place = access(root/fc.name(*job), True)
    docs, prev = chain(place)
    current = docs[-1]["step"] if docs else -1
    if current >= target:
        return
    if target == 32000:
        assert current >= 8000
    stamp = time.monotonic()
    cfg, net, opt, xs, ys = make(job)
    params = place/"config.json"
    if not params.exists():
        base.save(params, cfg)
    assert base.read(access(params, directory=False)) == cfg
    if docs:
        doc = restore(place, current, cfg, net, opt)
        last = doc["curve"][-1]
        assert last == record(net, xs, ys, current, last["peak"], last["floor"])
    print("BEGIN", *job, current, target, flush=True)
    for end in fc.SAVES:
        if end <= current or end > target:
            continue
        guard(root, spent, start)
        proof = None
        if current == 100:
            proof = ten(net, opt, xs, ys)
            restore(place, 100, cfg, net, opt)
        chunk, verified = [], []
        peak, floor = 0., 300
        for j in range(current+1, end+1):
            if j:
                out = base.step(net, opt, xs[0], ys[0])
                if 100 < j <= 110:
                    verified.append((j, out, base.digest(snapshot(net, opt))))
                    if j == 110:
                        assert proof == fc.signature(verified)
                peak, floor = max(peak, out[1]), min(floor, out[2])
            if j % 25 == 0:
                chunk.append(record(net, xs, ys, j, peak, floor if j else -1))
                peak, floor = 0., 300
            if j % 250 == 0:
                guard(root, spent, start)
        assert proof is None or len(verified) == 10
        sec = guard(root, spent, start)
        pt = file(place, end)
        state = snapshot(net, opt)
        # A completed checkpoint cannot be overwritten.
        if pt.exists():
            raise FileExistsError("checkpoint present without receipt")
        ticket = base.save(pt, state)
        doc = dict(step=end, cfg=fc.signature(cfg), prev=prev, state=base.digest(state),
                   file=ticket, model=base.digest(net.state_dict()), replay=proof, curve=chunk,
                   seconds=time.monotonic()-stamp)
        prev = base.save(pt.with_suffix(".json"), doc)
        stamp = time.monotonic()
        current = end
        if end in (100, 2000, 8000, 16000, 24000, 32000):
            # Only report cost and progress while the cohort is incomplete.
            print("SAVED", *job, end, round(sec, 1), flush=True)
    assert current == target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="parent of the dedicated study directory")
    p.add_argument("--to", type=int, choices=[8000, 32000], default=32000)
    opt = p.parse_args()
    setup()
    root = access(opt.work/fc.PREFIX, True)
    initial = time.monotonic()
    spent = cost(root)
    guard(root, spent, initial)
    for target in (8000, 32000):
        if target > opt.to:
            break
        for j, job in enumerate(fc.order()):
            if j % 6 == 0:
                cost(root)
            run(root, job, target, spent, initial)
        assert all(file(root/fc.name(*job), target).with_suffix(".json").exists()
                   for job in fc.order())
        print("All arms through", target, round(guard(root, spent, initial), 1), flush=True)


if __name__ == "__main__":
    main()
