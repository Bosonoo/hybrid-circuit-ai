"""Complete a two-layer donor exchange, verifying the archived predictions first.

Only needed for end-to-end reproduction. The public recount loads no models.
Use exclusively your own trusted outputs of grover_run.py.
"""
import argparse
from pathlib import Path
import os
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import crossgrid_sources as src
import crossseat_run as cs
from crossseat_run import r, c, rr, decks


def plain(root):
    p = root.absolute()
    assert ".." not in p.parts and not str(p).startswith("\\\\")
    for entry in (*reversed(p.parents), p):
        info = entry.lstat()
        if getattr(info, "st_file_attributes", 0) & (1024|4096|262144|4194304) or entry.is_symlink():
            raise ValueError("redirected or offline input")
    return p


def prepare(root, records, k, refit):
    a, i, t = k
    d = plain(r.site(root, i, a))
    pt = plain(d/f"step{t}.pt")
    js = plain(d/f"step{t}.json")
    proof = r.read(js)
    cfg, net, opt, xs, _ = r.make(i, a)
    pinned = records[k]
    assert r.sha(pt) == proof["file"]
    assert proof["config"] == c.seal(cfg) == pinned["config"]
    for name in ("net", "opt", "curve"):
        assert proof[name] == pinned[name]
    if not refit:
        assert r.sha(js) == pinned["ticket"] and r.sha(pt) == pinned["file"]
    # Refit tolerates different container bytes only, never different weights,
    # optimizer, trajectory or configuration. Check semantic digests on load.
    r.restore(d, cfg, net, opt, t)
    return net.eval(), xs


@torch.no_grad()
def one(net, xs, k, tables, backward):
    obs, masks, ordinary, practice = tables
    _, pair = net(xs[0][:, :2])
    stack = torch.cat(rr.split(pair, False), 1)
    sign = cs.masks(stack, False)
    assert rr.code(net(xs[0])[0]).replace(".", "") == practice[k]
    for name, v in sign.items():
        assert "".join("a" if bool(j) else "b" for j in v) == masks[k, name]
    assert masks[k, "both"] == "a"*32+"b"*32+"a"*32+"b"*32
    assert masks[k, "flip_both"] == "a"*32+"b"*64+"a"*32
    signs = {"both": sign["both"], "flip_both": sign["flip_both"],
             "complement": ~sign["both"]}
    matched = [name for name, v in sign.items() if torch.equal(v, signs["complement"])]
    result = {}
    for panel in ((2, 1) if backward else (1, 2)):
        base = rr.code(net(xs[panel])[0]).replace(".", "")
        assert all(ordinary[k, panel, j] == s for j, s in enumerate(base))
        cards = decks(panel)
        index = [(j, h, left, right) for j, (_, _, batch) in enumerate(cards)
                 for h, (left, right, _, _) in enumerate(batch)]
        if backward:
            index.reverse()
        a, b = torch.tensor([(l, g) for _, _, l, g in index]).T
        for name, mask in signs.items():
            outputs = []
            for z in range(0, len(index), 512):
                sl = slice(z, z+512)
                state = torch.where(mask[None], stack[a[sl]], stack[b[sl]])
                t = torch.full((len(state), 1), 47, dtype=torch.long)
                out = cs.apply(net, state, t, False)
                outputs += out.tolist()
            block = [[""]*len(batch) for _, _, batch in cards]
            for (j, h, _, _), v in zip(index, outputs, strict=True):
                block[j][h] = c.SYMBOLS[v]
            for j, line in enumerate(block):
                value = "".join(line)
                assert len(value) == len(line)
                if name == "complement":
                    for m in matched:
                        assert value == obs[k, panel, j, m]
                    result[panel, j] = value
                else:
                    assert value == obs[k, panel, j, name], (k, panel, name, j)
    return result


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if os.name == "nt":
        import ctypes
        system = ctypes.windll.kernel32
        system.SetPriorityClass(system.GetCurrentProcess(), 0x4000)
    initial = time.monotonic()
    src.anchored()
    root = plain(args.root)
    assert not any((q/".git").exists() for q in (root, *root.parents))
    tables = src.read_tables()
    proofs = {src.key(w): w for w in src.rows("grover_snapshots")}
    assert len(proofs) == 15*len(c.SAVES)
    out = []
    for arm in src.ELECTRIC:
        for i in (1, 2, 3):
            for step in src.STEPS:
                if time.monotonic()-initial > 1800 or shutil.disk_usage(root).free <= 17*2**30:
                    raise RuntimeError("time or space budget")
                k = arm, i, step
                net, cards = prepare(root, proofs, k, args.refit)
                main = one(net, cards, k, tables, False)
                assert main == one(net, cards, k, tables, True)
                for (p, j), values in sorted(main.items()):
                    out.append(dict(arm=arm, seed=i, step=step, panel=p, case=j,
                        answers=c.code([c.SYMBOLS.index(a) for a in values])))
                print("Checked", *k, len(main), round(time.monotonic()-initial, 2), flush=True)
    src.export("baba", out, args.write)
    print("Verified archived masks and decisions. Use crossgrid.py to check held transposes.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--refit", action="store_true")
    run(p.parse_args())
