"""WRITEBACK training and ten-update fresh-process replay.

Use trusted local scratch outside git. No network, GPU, dataset or
unrestricted checkpoint load. A second full fit can be made from the
same three parents, or from freshly rebuilt and verified parents.
"""
import argparse
import os
from pathlib import Path
import shutil
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grover_run as base
import writeback_cases as cases
import writeback_cell as cell

NETWORKS = (
    "5eb2eeb62ca5c599eda52dca5483ba1b3b03b24342d299fe5e9b2286637895cb",
    "d62b137476dae91cbd7a32bf7500acde7e6994d83d823b3bb44bce481af87b76",
    "b2ec9262094903470feac900679323cad8ff20b6dbfc66897fcbcebaef3633c0",
)
FIT_LIMIT = 5400
EXAM_LIMIT = 2700
SPACE_LIMIT = 300*2**20


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    if os.name == "nt":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        h = kernel.GetCurrentProcess()
        if not kernel.SetPriorityClass(h, 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    elif os.name == "posix":
        os.nice(5)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.get_default_dtype() == torch.float32


def external(d):
    d = d.resolve()
    assert d.is_dir() and all(not (a/".git").exists() for a in (d, *d.parents))
    return d


def check(root, start, offset, limit):
    assert root.resolve() == root
    assert shutil.disk_usage(root).free >= 17*2**30
    for f in root.rglob("*"):
        assert f.resolve() == f and not f.is_symlink()
    assert sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) <= SPACE_LIMIT
    elapsed = offset + time.monotonic() - start
    if elapsed > limit:
        raise RuntimeError("WRITEBACK time limit")
    return elapsed


def directory(work):
    root = external(work)/"v2writeback31"
    root.mkdir(exist_ok=True)
    assert root.resolve() == root
    return root


def parent(parents, i):
    d = base.site(external(parents), i, "rc")
    assert d.resolve() == d
    cfg, core, opt, xs, ys = base.make(i, "rc")
    fit = base.read(d/"fit.json")
    record = base.read(d/"check.json")
    assert fit["config"] == cfg == record["config"]
    assert record["original"] == base.sha(d/"fit.json")
    assert record["replay"] == cases.c.seal(fit["tape"])
    ticket = base.restore(d, cfg, core, opt, 32000)
    assert ticket["curve"] == fit["curve"] and ticket["tape"] == fit["tape"]
    assert base.digest(core.state_dict()) == NETWORKS[i - 1]
    assert base.same(core, xs, ys, 32000, ticket["curve"][-1])
    assert record["exam"] == base.assess(core, xs[2], ys[2], "reserved")
    assert record["exam"]["reserved"] == (114, 114, 110)[i-1]
    return core.requires_grad_(False).eval()


def version():
    return dict(scripts={**base.scripts(), **{
        k: base.sha(HERE/(k+".py")) for k in
        ("writeback_cases", "writeback_cell", "writeback_train")}},
        torch=str(torch.__version__), python=sys.version.split()[0])


def startpoint(seed, core):
    pen = cell.model(core, seed)
    opt = torch.optim.Adam(pen.parameters(), lr=.003, weight_decay=0., foreach=False,
                           betas=(.9, .999), eps=1.e-8)
    return pen, opt


def settings(core, pen, seed, arm):
    return dict(parent=base.digest(core.state_dict()), opening=base.digest(pen.state_dict()),
                seed=seed, arm=arm, draw=cases.DRAWS[seed-1], trips=cases.VISITS[seed-1],
                **version())


def pack(rows):
    first, target, second, later = [torch.tensor(col) for col in zip(*rows, strict=True)]
    return first, target, second, later


def stage(core, pen, opt, rows, j):
    x, a, request, y = pack(rows)
    _, old = core(x)
    opt.zero_grad(set_to_none=True)
    z = cell.second(core, pen, old, x[:, -1], a + 1, request)
    if j == 1:
        with torch.no_grad():
            silent = cell.second(core, pen, old, x[:, -1], a + 1, request, dry=True)
            assert torch.equal(silent, z)
    loss = F.cross_entropy(z, y)
    loss.backward()
    g = torch.nn.utils.clip_grad_norm_(pen.parameters(), 1., foreach=False,
                                       error_if_nonfinite=True)
    monitor = None
    if j in (1, 2):
        monitor = {k: float(p.grad.double().norm()) for k, p in pen.named_parameters()}
        assert all(p.grad is None for p in core.parameters())
        assert monitor["send.weight"] > 0
        assert all((v == 0 if j == 1 else v > 0) for k, v in monitor.items() if k != "send.weight")
    opt.step()
    outcome = cell.verdict(z.detach())[1] == y
    return (loss.item(), float(g), int(outcome.sum())), monitor


def fingerprint(j, pen, opt, batch, stats):
    return dict(step=j, weights=base.digest(pen.state_dict()),
                optimizer=base.digest(opt.state_dict()),
                random=base.digest(torch.get_rng_state()), batch=batch, stats=list(stats))


def save(path, cfg, pen, opt, proof):
    assert not path.exists() and not path.with_suffix(".json").exists()
    data = dict(params=pen.state_dict(), opt=opt.state_dict(), random=torch.get_rng_state())
    name = base.save(path, data)
    base.save(path.with_suffix(".json"), dict(file=name, cfg=cfg, proof=proof))


def load(path, cfg, pen, opt, step):
    rec = base.read(path.with_suffix(".json"))
    assert rec["cfg"] == cfg and rec["file"] == base.sha(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    pen.load_state_dict(data["params"])
    opt.load_state_dict(data["opt"])
    torch.set_rng_state(data["random"])
    p = rec["proof"]
    assert fingerprint(step, pen, opt, p["batch"], p["stats"]) == p
    return p


def fit(d, core, seed, arm, guard):
    t0 = time.monotonic()
    d.mkdir()
    pen, opt = startpoint(seed, core)
    cfg = settings(core, pen, seed, arm)
    tape, rows, gradients = [], [], []
    for j, (data, batch) in enumerate(cases.schedule(seed, arm), 1):
        stats, grad = stage(core, pen, opt, data, j)
        rows.append(stats)
        if grad is not None:
            gradients.append(grad)
        if j in range(100, 111) or j == 4096:
            proof = fingerprint(j, pen, opt, batch, stats)
            tape.append(proof)
            if j in (100, 4096):
                save(d/f"step{j}.pt", cfg, pen, opt, proof)
        if j % 512 == 0:
            guard()
    assert j == 4096 and len(tape) == 12
    assert base.digest(core.state_dict()) == cfg["parent"] == NETWORKS[seed-1]
    proof = dict(config=cfg, trace=tape, rows=rows, gradients=gradients)
    base.save(d/"fit.json", dict(proof=proof, elapsed=time.monotonic()-t0))


def restart(d, core, seed, arm):
    t0 = time.monotonic()
    pen, opt = startpoint(seed, core)
    cfg = settings(core, pen, seed, arm)
    truth = base.read(d/"fit.json")["proof"]
    assert cfg == truth["config"]
    tape = truth["trace"]
    assert load(d/"step100.pt", cfg, pen, opt, 100) == tape[0]
    for j, (data, batch) in enumerate(cases.schedule(seed, arm), 1):
        if j == 100:
            assert batch == tape[0]["batch"]
        if 100 < j <= 110:
            stats, _ = stage(core, pen, opt, data, j)
            assert fingerprint(j, pen, opt, batch, stats) == tape[j-100]
            assert list(stats) == truth["rows"][j-1]
        if j == 110:
            break
    assert j == 110
    assert load(d/"step4096.pt", cfg, pen, opt, 4096) == tape[-1]
    assert len(truth["rows"]) == 4096
    assert len(tape) == 12
    proof = dict(fit=cases.c.seal(truth), steps=cases.c.seal(tape[1:-1]),
                 final=base.digest(pen.state_dict()))
    base.save(d/"check.json", dict(proof=proof, elapsed=time.monotonic()-t0))


def trials(root, seed, arm):
    return root/f"s{seed}_{arm}"


def main():
    begin = time.monotonic()
    setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("phase", choices=["fit", "check"])
    parser.add_argument("--elapsed", type=int, default=0)
    args = parser.parse_args()
    assert args.elapsed >= 0
    root = directory(args.work)
    if args.phase == "fit":
        assert not list(root.iterdir())
    else:
        assert not (root/"check.json").exists()
        anchor = base.read(root/"fit.json")
        assert anchor["clock"] <= args.elapsed
    def guard():
        return check(root, begin, args.elapsed, FIT_LIMIT)
    hashes = {}
    for i in cases.SEEDS:
        core = parent(args.parents, i)
        starts = []
        for arm in cases.ARMS:
            guard()
            d = trials(root, i, arm)
            if args.phase == "fit":
                fit(d, core, i, arm, guard)
            else:
                restart(d, core, i, arm)
            data = base.read(d/"fit.json")["proof"]
            starts.append(data["config"]["opening"])
            hashes[d.name] = cases.c.seal(data)
            print("WRITEBACK", args.phase, d.name, hashes[d.name][:16], round(guard(), 2), flush=True)
        assert len(set(starts)) == 1
    if args.phase == "check":
        assert hashes == anchor["hashes"]
    base.save(root/(args.phase+".json"), dict(clock=guard(), hashes=hashes))


if __name__ == "__main__":
    main()
