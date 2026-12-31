"""Compare previous and new private proofs before exporting TWOINKS symbol tables."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twoinks_run as driver
import twoinks_count as public
from twoinks_run import tr, c, a, base


def collect(work, write):
    previous = driver.records(tr.directory(work))
    folder = driver.root(work)
    p, q = [base.read(folder/(name+".json")) for name in ("exam", "repeat")]
    proof = p["proof"]
    assert proof == q["proof"] and proof["scripts"] == driver.version()
    assert proof["previous"] == c.c.seal(previous)
    assert 0 < p["clock"] <= q["clock"] < driver.BUDGET
    assert set(proof["results"]) == set(previous["results"])
    items, reports = [], []
    public_prior = a.attempts()
    for i in c.SEEDS:
        for arm in a.MODES:
            fit = proof["results"][f"{i}_{arm}"]
            prior = previous["results"][f"{i}_{arm}"]
            assert fit["writer"] == prior["model"]
            for part in c.PANELS:
                tag = dict(seed=i, arm=arm, panel=part)
                rows = fit[part]["rows"]
                old = prior[part]
                n = len(c.exams()[part])
                assert len(rows) == n and public_prior[i, arm, part] == old["rows"]
                for j, symbols in enumerate(rows):
                    public.audit(old["rows"][j], old["rows"][j ^ 1], public.decode(symbols), arm == "null")
                    item = dict(**tag, j=j, paths=symbols)
                    items.append(item)
                reports.append(dict(**tag, histories=n, writer=fit["writer"], prior=c.c.seal(old),
                    programs=c.c.seal(proof["scripts"]), cohort=proof["previous"],
                    choices=c.c.seal(rows), gap=fit[part]["gap"]))
    assert len(items) == 5220 and len(reports) == 30
    public.table("items", items, 1044, write)
    public.table("runs", reports, 30, write)
    if write:
        public.table("cost", [dict(first=p["clock"], both=q["clock"])], 1, write)
    else:
        cost, = public.r.rows("cost", public.FAMILY)
        assert 0 < float(cost["first"]) <= float(cost["both"]) < driver.BUDGET
    print("TWOINKS", len(items), "rows", sum(len(r["paths"]) for r in items), "decisions")
    return q["clock"]


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    start = time.monotonic()
    tr.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--elapsed", type=int, required=True)
    parser.add_argument("--write", action="store_true")
    p = parser.parse_args()
    previous = collect(p.work, p.write)
    assert previous <= p.elapsed
    print("Cumulative", round(driver.guard(driver.root(p.work), start, p.elapsed), 3))
