"""R3IR. Re-score the old and new interruption checks, including the lesion."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from intent_report import validate, pct, ROOT, N


def collect(code):
    folder = ROOT / code
    rows = []
    seen = {}
    for s in "123":
        for arm in "CG":
            name = arm+s
            d = json.loads((folder/(name+".json")).read_text(encoding="utf-8"))
            fit = json.loads((folder/(name+"_fit.json")).read_text(encoding="utf-8"))
            assert fit["tag"] == name == d["tag"]
            assert d.get("ended", 0)>=d["started"] and d["count"]==N
            assert seen.setdefault(s, (fit["training"], d["sets"])) == (fit["training"], d["sets"])
            for model, unit in d["controls"].items():
                u = unit["U"]
                assert u["n"]==128 and u["ticks"]==3104 and u["messages"]==14
                passed, drop = [], []
                for condition in ["original","fresh","colour"]:
                    for timing in ["moving","waiting"]:
                        r = validate(unit[condition][timing])
                        passed.append(r["pass"])
                        if "drop" in r:
                            drop.append(r["drop"]>=50)
                        rows.append(dict(model=arm+model, seed=s, panel=condition, timing=timing, **r,
                                         visits=u["complete"], quiet=u["quiet"], ink=u["false_ink"],
                                         trace=u["vision"]["start_and_finish_pct"], U=int(u["passed"])))
                assert unit["motor"] == all(passed)
                assert unit["loss"] == (len(drop)==4 and all(drop))
                assert (all(passed) and u["passed"] and unit["loss"]) == unit["passed"]
    keys = tuple(dict.fromkeys(k for r in rows for k in r))
    with (folder/"per_panel.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("checked", len(rows))


if __name__=="__main__":
    collect("R3IR")
