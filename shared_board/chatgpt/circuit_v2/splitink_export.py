"""Cross-check every fit, restart and replay before exporting SPLITINK decisions."""
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splitink_exam as ex
import splitink_count as public
from splitink_exam import train, base, f, c, tr

BATCH = 1420


def collect(root, write):
    p, q, x, y = (base.read(root/(a+".json")) for a in ("fit", "check", "exam", "repeat"))
    assert 0 < p["clock"] <= q["clock"] < train.FIT
    assert 0 < x["clock"] <= y["clock"] < train.EXAM
    assert p["hashes"] == q["hashes"] == x["proof"]["parents"]
    assert x["proof"] == y["proof"]
    assert x["proof"]["scripts"] == ex.version()
    studies = x["proof"]["data"]
    assert len(studies) == 27 and len(p["hashes"]) == 18
    fits, rates, curve, reports, rows = [], [], [], [], []
    models = train.known()
    for k, i in c.jobs():
        initial = studies[f"{k}_{i}_null"]["model"]
        for arm in c.MODELS:
            key = f"{k}_{i}_{arm}"
            part = studies[key]
            tag = dict(table=k, seed=i, arm=arm)
            assert all(part[q] == v for q, v in tag.items())
            assert set(part["panels"]) == set(c.PANELS)
            if arm in c.ARMS:
                dest = train.trials(root, k, i, arm)
                data = base.read(dest/"fit.json")["proof"]
                check = base.read(dest/"check.json")
                cfg = data["config"]
                tape = data["trace"]
                assert f.signature(data) == p["hashes"][key] == check["fit"]
                assert check["steps"] == f.signature(tape[1:-1])
                assert part["model"] == check["final"] == tape[-1]["weights"]
                assert cfg["parent"] == models[k, i] and cfg["opening"] == initial
                assert cfg["lessons"] == f.signature(c.draw(k, i))
                assert cfg["start"] == f.STARTS[i-1]
                assert len(data["rows"]) == 4096
                fits.append(dict(**tag, start=cfg["start"], parent=cfg["parent"],
                                 initial=initial, lessons=cfg["lessons"], digest=check["fit"],
                                 restart=check["steps"], final=check["final"],
                                 optimizer=tape[-1]["optimizer"], schedule=tape[-1]["batch"],
                                 code=f.signature(cfg["splitink"]), python=cfg["python"],
                                 torch=cfg["torch"]))
                assert len(data["gradients"]) == 2
                for step, grad in enumerate(data["gradients"], 1):
                    for name, val in sorted(grad.items()):
                        rates.append(dict(**tag, step=step, name=name, norm=val))
                for j in range(0, 4096, 64):
                    block = data["rows"][j:j+64]
                    curve.append(dict(**tag, step=j+64, examples=64*32,
                                      correct=sum(r[2] for r in block),
                                      loss=sum(r[0] for r in block)/64,
                                      maxgrad=max(r[1] for r in block)))
            for panel in c.PANELS:
                run = part["panels"][panel]
                items = run["items"]
                assert len(items) == len(c.questions(k, panel))
                reports.append(dict(**tag, panel=panel, n=len(items), writer=part["model"],
                                    logits=run["logits"], items=f.signature(items), gap=run["gap"],
                                    largest=run["largest"], version=f.signature(x["proof"]["scripts"])))
                for j, row in enumerate(items):
                    ms = dict(zip(("d"+name for name in c.MASKS), row["margin"], strict=True))
                    rows.append(dict(**tag, panel=panel, j=j, sent=row["sent"], first=row["first"],
                                     paths=public.encode(row["paths"]), **ms))
    assert len(rows) == 9*(210+84+256+80+230+82)
    public.items(rows)
    for name, buf in [("fits", fits), ("grad", rates), ("curve", curve), ("runs", reports),
                      ("items", rows)]:
        public.table(name, buf, BATCH, write)
    if write:
        public.table("time", [dict(fit=p["clock"], checked=q["clock"], exam=x["clock"],
                                   repeated=y["clock"])], 1, write)
    else:
        row, = public.r.rows("time", public.FAMILY)
        assert 0 < float(row["fit"]) <= float(row["checked"]) < train.FIT
        assert 0 < float(row["exam"]) <= float(row["repeated"]) < train.EXAM
    print(len(rows), "SPLITINK histories", len(reports), "panels", len(fits), "fits")


def main():
    before = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--elapsed", type=int, default=0)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    assert a.elapsed >= 0
    tr.setup()
    root = train.directory(a.work)
    collect(root, a.write)
    tr.check(root, before, a.elapsed, train.EXAM)


if __name__ == "__main__":
    main()
