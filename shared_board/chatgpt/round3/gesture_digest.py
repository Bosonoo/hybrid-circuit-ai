"""Recompute scores and paired uncertainty from saved R3G results, with no model."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gesture_test import ARMS, N, OUT, PANELS, PROTOCOL, pct, unpack
from gesture_train import BATCH, STEPS, save

METRICS = ("original", "counterfactual", "point", "both", "all_four", "unknown", "corrected",
           "neighbor", "stale", "reverse", "letter", "pen", "height", "whole", "twin_complete")
INTERVALS = ("point", "reverse", "pen", "corrected", "unknown", "neighbor", "twin_complete")
DROPS = ("shuffle", "clear", "no_border", "no_pixels")


def bootstrap(b, salt):
    # Both histories and every prompt in a pair stay together. Reuse the
    # same weights for between-model and within-history paired differences.
    return np.random.default_rng(salt).multinomial(b, np.full(b, 1/b), size=2000).astype(float) / b


def ci(x, weights):
    return [round(float(v), 3) for v in (100 * x.mean(), *np.percentile(100 * (weights @ x), [2.5, 97.5]))]


def grades(s):
    p = s["primary"]
    floors = dict(original=80, counterfactual=80, reverse=80, unknown=90,
                  corrected=80, neighbor=80, pen=70)
    res = {k: p[k] >= v for k, v in floors.items()}
    for k in ("shuffle", "clear"):
        res[k] = p["point"] - s[k]["point"] >= 30
    return res


def analyze(folder=PROTOCOL, panels=PANELS, arms=ARMS):
    p = OUT / folder
    out, practice, sample = {}, {}, {}
    for seed in [1, 2, 3]:
        for arm in arms:
            tag = arm + str(seed)
            read = lambda file: json.loads((p / f"{tag}_{file}.json").read_text(encoding="utf-8"))
            train, data = read("fit"), read("test")
            assert train["model"] == data["model"]
            assert data["arm"] == train["arm"] == arm and data["seed"] == train["seed"] == seed
            assert train["batch"] == BATCH and train["updates"] == train["curve"][-1][0] == STEPS
            sig = train["first"], train["last"]
            assert practice.setdefault(seed, sig) == sig
            assert [d["panel"] for d in data["panels"]] == list(panels)
            out[tag] = dict(params=train["weights"], elapsed=train["ended"]-train["started"], panels=[])
            for d in data["panels"]:
                salt, b = d["panel"], d["pairs"]
                assert sample.setdefault(salt, d["data"]) == d["data"] and b == N
                bits = d["bits"]
                s = {key: pct(v) for key, v in bits.items()}
                assert s == d["percent"]
                if arm[-1] == "E":
                    assert bits["slow"] == bits["primary"]
                a = {key: unpack(v) for key, v in bits.items()}
                weights = bootstrap(b, salt+3417)
                conf = {k: ci(a["primary"][k], weights) for k in INTERVALS}
                diffs = {k: ci(a["primary"]["point"] - a[k]["point"], weights) for k in DROPS}
                g = grades(s)
                out[tag]["panels"].append(dict(salt=salt, good=g, passed=all(g.values()), score=s,
                                                ci=conf, drops=diffs, arrays=a))
    sizes = [v["params"] for v in out.values()]
    assert max(sizes) / min(sizes) < 1.01

    comparisons = {}
    for a in arms:
        for index, low in enumerate("GFS"):
            if a[index] == low:
                continue
            other = a[:index] + low + a[index+1:]
            if other not in arms:
                continue
            rows = []
            for seed in "123":
                for x, y in zip(out[a+seed]["panels"], out[other+seed]["panels"], strict=True):
                    assert x["salt"] == y["salt"]
                    weights = bootstrap(N, x["salt"]+3417)
                    deltas = {}
                    for key in ("primary", "familiar"):
                        delta = x["arrays"][key]["point"] - y["arrays"][key]["point"]
                        deltas[key] = ci(delta, weights)
                    diff = {k: x["score"][k]["point"] - y["score"][k]["point"] for k in deltas}
                    ok = diff["primary"] >= 10 and diff["familiar"] >= -2
                    rows.append(dict(salt=x["salt"], seed=int(seed), passed=ok, **deltas))
            comparisons[a+"-"+other] = dict(paired=rows, passed=all(z["passed"] for z in rows))
    lines = []
    for a in arms:
        for seed in "123":
            for m in out[a+seed]["panels"]:
                del m["arrays"]
                score = m["score"]
                line = [a+seed, str(m["salt"]), str(int(m["passed"]))]
                values = [score["primary"][k] for k in METRICS]
                values.extend([score[k]["point"] for k in DROPS+("slow", "short", "familiar")])
                values.extend(score["cross"][s] for s in ("exchanged", "exchange_both", "exchange_all"))
                lines.append(",".join(line + [f"{v:.4f}" for v in values]))
    header = ("model", "panel", "pass") + METRICS + DROPS + ("slow", "short", "familiar",
                                                              "exchange", "exchange_both", "exchange_all")
    table = ",".join(header) + "\n" + "\n".join(lines) + "\n"
    (p / "per_panel.csv").write_text(table, encoding="utf-8", newline="\n")
    save(p / "digest.json", dict(scores=out, contrasts=comparisons))
    print(len(out), "models", len(lines), "panels", sum(int(v["passed"]) for v in comparisons.values()),
          "contrasts at the registered gain")


if __name__ == "__main__":
    analyze()
