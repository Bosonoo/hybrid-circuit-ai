"""Produce compact primal and dual witnesses for the three distances.

Requires the public SPLITINK decisions and outcome-independent trips.
Reversal changes execution order only, not coefficient or vertex order.
"""
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkruler_opt as opt
import splitink_count as parent


def table(key, data, write):
    # Independent generated files. No replacement of existing results.
    import csv
    import io
    folder = parent.r.ROOT
    seen = []
    assert data
    for j, a in enumerate(range(0, len(data), 1100), 1):
        name = folder / f"inkruler_{key}_{j:03d}.csv"
        buf = io.StringIO()
        out = csv.DictWriter(buf, list(data[0]), lineterminator="\n")
        out.writeheader()
        for r in data[a:a+1100]:
            assert list(r) == list(data[0])
            out.writerow(r)
        b = buf.getvalue().encode("ascii")
        assert len(b) < 900000
        if write and not name.exists():
            with name.open("xb") as f:
                f.write(b)
        assert name.read_bytes().replace(b"\r\n", b"\n") == b
        seen.append(name)
    assert seen == sorted(folder.glob(f"inkruler_{key}_???.csv"))


def generate(reverse, tick):
    old = parent.items(parent.r.rows("items", parent.FAMILY))
    result = []
    for (k, i, a, p) in sorted(old, reverse=reverse):
        cards = parent.c.questions(k, p)
        jobs = old[k, i, a, p]
        for j in sorted(jobs, reverse=reverse):
            tick()
            _, _, choices, margins = jobs[j]
            assert len(margins) == len(choices) == 10
            ref = [t[0] for t in choices[:8]]
            assert min(ref) >= 0
            names = [cards[j ^ 1][-1], cards[j][-1]]
            assert names[0] != names[1]
            for y in ref:
                if y not in names:
                    names.append(y)
            winners = tuple(names.index(y) for y in ref)
            out = dict(table=k, seed=i, arm=a, panel=p, j=j, code="".join(map(str, winners)))
            for mode in ("free", "sign", "full"):
                out[mode+"_p"], out[mode+"_d"] = opt.certificate(winners, margins[:8], mode)
            result.append(out)
    assert len(result) == 8478
    return sorted(result, key=lambda x:tuple(x[t] for t in ("table", "seed", "arm", "panel", "j")))


if __name__ == "__main__":
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--elapsed", type=int, default=0)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    assert __debug__ and sys.flags.isolated and a.elapsed >= 0

    def clock():
        if time.monotonic() - start + a.elapsed >= 7200:
            raise RuntimeError("INKRULER time cap")

    data = generate(a.reverse, clock)
    table("proof", data, a.write)
    clock()
    print("INKRULER", len(data)*3, "optimization certificates", round(time.monotonic()-start, 2))
