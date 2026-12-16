"""Grade exactly the preannounced comparisons. No model needed."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def compare():
    path = ROOT / "R3NR"
    arms = {}
    for kind in "FOT":
        with (ROOT / ("R3NR"+kind) / "per_panel.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 72
        arms[kind] = {(v["model"], v["panel"], v["case"]): v for v in rows}
    conclusions = []
    for model in [f+"PE"+s for f in "CG" for s in "123"]:
        same = lambda kind: json.loads((ROOT / ("R3NR"+kind) / f"{model}_fit.json").read_text())
        o, t = same("O"), same("T")
        assert all(o[k] == t[k] for k in ["parent", "start", "index", "practice", "trainable", "total"])
        for panel in ("287813", "524383"):
            score = lambda arm, name: arms[arm][model, panel, name]
            def diff(a, b, name, task):
                return round(float(score(a, name)[task]) - float(score(b, name)[task]), 4)
            gain = [diff("T", "O", k, "pen") for k in ["before", "after"]]
            keep = [diff("T", "F", "six", k) for k in ["point", "pen"]]
            flags = {k: int(score("T", k)["pass"]) for k in ("six", "before", "after", "twelve", "word")}
            ok = all(flags[k] for k in ("six", "before", "after")) and min(gain) >= 25 and min(keep) >= -3
            conclusions.append(dict(model=model, panel=panel, passed=int(ok), **flags,
                                    pen_before=gain[0], pen_after=gain[1], point_change=keep[0], pen_change=keep[1]))
    with (path / "decision.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=conclusions[0], lineterminator="\n")
        w.writeheader()
        w.writerows(conclusions)
    print(sum(c["passed"] for c in conclusions), "of", len(conclusions))


if __name__ == "__main__":
    compare()
