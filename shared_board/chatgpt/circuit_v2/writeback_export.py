"""Release choices, checks and learning curves without weights or machine identifiers."""
import argparse
import math
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grover_run as base
import writeback_cases as c
import writeback_train as tr
import writeback_exam as exam
import writeback_public as pub


def extract(root):
    ready = exam.ready(root)
    exam1 = base.read(root/"exam.json")
    exam2 = base.read(root/"repeat.json")
    proof = exam1["proof"]
    assert proof == exam2["proof"]
    assert proof["plans"] == ready and proof["paths"] == tr.version()
    assert proof["examiner"] == base.sha(HERE/"writeback_exam.py")
    assert proof["panels"] == c.c.seal(c.exams())
    assert 0 < exam1["clock"] <= exam2["clock"] <= tr.EXAM_LIMIT
    assert set(proof["results"]) == {f"{i}_{a}" for i in c.SEEDS for a in pub.MODES}
    items, alphabet, checks, curves, runs, grads, costs = [], [], [], [], [], [], []
    for i in c.SEEDS:
        for a in pub.MODES:
            row = dict(seed=i, arm=a)
            data = proof["results"][f"{i}_{a}"]
            model = data["model"]
            if a != "null":
                d = tr.trials(root, i, a)
                fit = base.read(d/"fit.json")
                resume = base.read(d/"check.json")
                full, later = fit["proof"], resume["proof"]
                cfg = full["config"]
                assert model == later["final"] == full["trace"][-1]["weights"]
                assert later["fit"] == c.c.seal(full)
                assert cfg["opening"] == proof["results"][f"{i}_null"]["model"]
                assert cfg["parent"] == tr.NETWORKS[i-1]
                assert (cfg["seed"], cfg["arm"]) == (i, a)
                costs.append(dict(**row, fit=fit["elapsed"], check=resume["elapsed"]))
                runs.append(dict(**row, initial=cfg["opening"], final=model, parent=cfg["parent"],
                                 jobs=cfg["draw"], visits=cfg["trips"], fit=later["fit"],
                                 schedule=full["trace"][-1]["batch"], ten=later["steps"],
                                 optimizer=full["trace"][-1]["optimizer"]))
                assert len(full["rows"]) == 4096
                for m in range(0, 4096, 128):
                    block = full["rows"][m:m+128]
                    loss, norm, wins = zip(*block, strict=True)
                    assert all(math.isfinite(v) for v in loss + norm)
                    curves.append(dict(**row, epoch=m//128 + 1, step=m+128,
                                       loss=statistics.mean(loss), grad=max(norm), correct=sum(wins), n=4096))
                for j, values in enumerate(full["gradients"], 1):
                    for name, val in sorted(values.items()):
                        grads.append(dict(**row, step=j, parameter=name, norm=val))
            for part in c.PANELS:
                info = data[part]
                cases = c.exams()[part]
                checks.append(dict(**row, panel=part, model=model, digest=c.c.seal(info),
                                   distinct=-1 if part != "onward" else info["distinct"], gap=info["gap"]))
                for j, ((u, v), x) in enumerate(zip(cases, info["rows"], strict=True)):
                    decisions = "".join(pub.code(x[key]) for key in pub.FRONT)
                    items.append(dict(**row, panel=part, j=j, left=u, right=v, decisions=decisions))
                    if part == "onward":
                        alphabet.append(dict(**row, j=j, **{key: "".join(map(pub.code, x[key])) for key in c.SWEEPS}))
    assert len(items) == 5220 and len(alphabet) == 4050 and len(checks) == 30
    run = dict(seed=0, arm="cumulative", fit=base.read(root/"fit.json")["clock"],
               check=base.read(root/"check.json")["clock"])
    assert run["fit"] <= run["check"] <= tr.FIT_LIMIT
    costs.append(run)
    costs.append(dict(seed=0, arm="exam_both", fit=exam1["clock"], check=exam2["clock"]))
    return (dict(items=items, alphabet=alphabet, checks=checks, curves=curves, runs=runs, grads=grads),
            costs, exam2["clock"])


if __name__ == "__main__":
    begin = time.monotonic()
    tr.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--elapsed", type=int, default=0)
    a = p.parse_args()
    root = tr.directory(a.work)
    tab, costs, past = extract(root)
    assert a.elapsed >= past
    pub.issue(tab, a.write)
    if a.write:
        pub.issue(dict(costs=costs), True)
    else:
        assert len(costs) == len(pub.read("costs"))
    used = tr.check(root, begin, a.elapsed, tr.EXAM_LIMIT)
    print("WRITEBACK verified", len(tab["items"]), len(tab["alphabet"]), "elapsed", round(used, 3))
