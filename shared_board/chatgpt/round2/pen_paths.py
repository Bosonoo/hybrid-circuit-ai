"""Extract the first completed or timed-out example of each shape. Do not choose by score.

Each ink point is the simulated position at the end of one pen-down
tick. No smoothing, interpolation, screenshot or movement with pen up.
"""
from pathlib import Path
import sys
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, save_json, load_json
from pen_lesson import KINDS


def samples(prefix):
    out = {}
    for a in "CG":
        for s in "123":
            name = a+s
            f = WORK/f"{prefix}_{name}_bench_examples.json"
            rec = load_json(f)["first_by_kind"]
            assert sorted(rec)==sorted(KINDS)
            items = {}
            for k in KINDS:
                d = rec[k]
                assert d["kind"]==d["metrics"]["kind"]==k
                for path in (d["ink"],d["intended"]):
                    assert all(len(x)==2 and all(math.isfinite(v) and 0<=v<=128 for v in x) for x in path)
                items[k] = dict(target=d["intended"],ink=d["ink"],started=bool(d["metrics"]["started"]),
                                made=bool(d["metrics"]["made"]),coverage3=d["metrics"]["coverage3"])
            out[name] = items
    return out


if __name__=="__main__":
    prefix = sys.argv[1] if len(sys.argv)>1 else "D1"
    file = HERE/"results"/prefix/"paths.json"
    x = samples(prefix)
    if "--export" in sys.argv:
        save_json(file,x,compact=True)
    assert load_json(file)==x
    print("Verified",sum(len(rows) for rows in x.values()),"first samples")
