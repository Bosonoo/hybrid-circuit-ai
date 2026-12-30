"""Evaluate BLOCKSWAP after FACTORTABLE scoring. No fitting or model edits."""
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import factortable_cases as fc
import factortable_exam as ex
import factortable_train as tr
import factortable_layout as gl
import grover_run as base
import blockswap_core as bc

MAX_SECS = 3600
MAX_BYTES = 250*2**20


@torch.no_grad()
def assess(net, xs, cells, stamp, reverse):
    net.eval()
    points, mirror = gl.layout(cells)
    order, opposite = torch.tensor(points)[:, :2], torch.tensor(mirror)
    native = [gl.code(ex.classify(net(x)[0]).tolist()) for x in xs]
    assert native == stamp["natural"]
    views = []
    for x in xs:
        pair = net(x[:, :2])[1]
        hidden = torch.cat((*pair[0], *pair[1]), dim=1)
        assert hidden.shape == (len(x), 128)
        views.append(hidden)
    h = views[0]
    assert base.digest(h) == stamp["hidden"]
    full = torch.cat(views)
    # All grid points in one call remove potential batch-size effects for
    # the balanced diagnostic. Only practised donors go into the swaps.
    joint = net(torch.cat(xs)[:, :2])[1]
    grid = torch.cat((*joint[0], *joint[1]), dim=1)
    torch.testing.assert_close(grid, full, rtol=3.e-5, atol=3.e-6)
    vv = bc.fractions(grid.numpy(), cells)
    result = {}
    masks = {"physical": gl.fixed()["physical"],
             **{name: bc.split(name) for name in bc.BLOCKS}}
    for name in (tuple(masks)[::-1] if reverse else masks):
        bits = masks[name]
        one, two = ex.surgery(net, h, bits, order, reverse)
        known = opposite >= 0
        assert torch.equal(one[opposite[known]], two[known])
        pack = dict(bits=bits, forward=gl.packed(one.tolist()),
                    inverse=gl.packed(two[~known].tolist()),
                    digest=fc.signature([one.tolist(), two.tolist()]))
        if name == "physical":
            assert pack == stamp["splits"]["physical"]
        else:
            result[name] = pack
    return dict(natural=native, hidden=stamp["hidden"], full=base.digest(grid),
                model=stamp["model"], energy=vv, splits=result)


def study(root, job, stamp, reverse=False):
    cfg, net, opt, _, _ = tr.make(job)
    d = tr.access(root/fc.name(*job))
    assert ex.read(d/"config.json") == cfg
    receipt = tr.restore(d, 32000, cfg, net, opt)
    assert stamp["model"] == receipt["model"]
    xs, _ = tr.data(job[0], job[2], True)
    return assess(net, xs, fc.full(job[0]), stamp, reverse)


def verify(root):
    ex.verify_cohort(root)
    main = tr.access(root/"assess")
    assert ex.time_used(main) <= ex.LIMIT
    # The original public predictions and grades have to be present.
    first = [v for v in gl.load("runs") if v["split"] == "physical" and v["step"] == "32000"]
    assert len(first) == len(fc.order())
    stamps = {}
    for job, doc in zip(fc.order(), first):
        assert job == (int(doc["table"]), int(doc["seed"]), doc["arm"])
        result = ex.comparison(main, job)[0]["steps"]["32000"]
        assert result["natural"] == [doc[k] for k in ("practice", "monitor", "reserved")]
        assert doc["model"] == result["model"] and doc["hidden"] == result["hidden"]
        assert doc["digest"] == result["splits"]["physical"]["digest"]
        stamps[job] = result
    assert sum(1 for _ in gl.load("gates")) >= 1
    return stamps


def export(out, write):
    records, pieces, energies, durations = [], [], [], []
    for job in fc.order():
        doc, first, second = ex.comparison(out, job)
        durations.append(bc.public_record(job, dict(seconds=first, reverse=second)))
        for k in bc.BLOCKS:
            tab = doc["splits"][k]
            item = dict(model=doc["model"], hidden=doc["hidden"], grid=doc["full"],
                        split=k, template=bc.SHAPES[k], digest=tab["digest"])
            records.append(bc.public_record(job, item))
            energies.append(bc.public_record(job, dict(block=k, **doc["energy"][k])))
            for d in ("forward", "inverse"):
                for j, part in enumerate(tab[d]):
                    pieces.append(bc.public_record(job, dict(split=k, direction=d, index=j, choices=part)))
    gl.save("blockruns", records, write)
    gl.save("blockenergy", energies, write)
    gl.save("blocksymbols", pieces, write, per=1800)
    if write:
        gl.save("blocktime", durations, write)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("phase", choices=("exam", "reverse", "export"))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    t0 = time.monotonic()
    tr.setup()
    root = tr.access(args.path/fc.PREFIX)
    out = tr.access(args.path/bc.PREFIX, create=True)
    stamps = verify(root)
    if args.phase == "export":
        export(out, args.write)
        return
    assert not args.write
    reverse = args.phase == "reverse"
    elapsed = ex.time_used(out)
    for job in (fc.order()[::-1] if reverse else fc.order()):
        first, second = ex.passfiles(out, job)
        if (second if reverse else first).exists():
            continue
        if reverse:
            assert first.exists()
        stored = sum(f.stat().st_size for f in out.iterdir())
        start = time.monotonic()
        if start-t0+elapsed >= MAX_SECS or stored > MAX_BYTES-4*2**20:
            raise RuntimeError("assessment limit")
        if shutil.disk_usage(out).free <= tr.MIN_SPACE+4*2**20:
            raise RuntimeError("local reserve")
        result = study(root, job, stamps[job], reverse)
        if reverse:
            assert result == ex.read(first)["doc"]
            base.save(second, dict(seconds=time.monotonic()-start, digest=fc.signature(result)))
        else:
            base.save(first, dict(seconds=time.monotonic()-start, doc=result))
        print(args.phase, *job, round(time.monotonic()-start, 3), flush=True)
    print("Phase", time.monotonic()-t0, "Total", ex.time_used(out))
    assert elapsed+time.monotonic()-t0 <= MAX_SECS


if __name__ == "__main__":
    main()
