"""COUNTERNAMES public recount. No model or training dependency by default."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import argparse
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heavyrows_sparse import signature, csv_file, RUNS
from heavyrows import read

SOURCES = ("counternames_cases", "counternames_exam", "dovetail_cases", "dovetail_cell",
           "rowload_fit", "rowload_exam", "rowload_proof", "foothold_lp",
           "coattain", "polywrite", "heavyrows_exam")
PANELS = ("plain", "reword", *("gap"+str(j) for j in range(8)))
META = ("mode", "seed")
KEEP = ("panel", "universal", "fixed", "adapt", "receipt")
COLUMNS = ("panel", "pair", "side", "role", "initial_l", "initial_h", "final_l", "final_h",
           "correct", "confident", "early", "post_l", "post_h", "site_l", "site_h",
           "universal", "fixed", "adapt", "receipt")
EPS = 1000  # integer steps of 1e-8 in logit units


def table(name, j=1):
    return HERE/"metrics"/f"counternames_{name}_{j:03d}.csv"


def collect(root, write):
    checks, times = [], []
    for group, (mode, seed) in enumerate(RUNS):
        a, b = [json.loads((root/"counternames"/f"{mode}_{seed}{suffix}.json").read_bytes())
                for suffix in ("", "_back")]
        data = a["doc"]
        assert data == b["doc"]
        times.append(dict(mode=mode, seed=seed, first=a["seconds"], second=b["seconds"]))
        rows = []
        for x in data["panels"]:
            checks.append(dict(mode=mode, seed=seed, deck=data["deck"], forward=signature(data),
                               reverse=signature(b["doc"]), **{k: v for k, v in x.items() if k != "rows"}))
            rows.extend({**dict(mode=mode, seed=seed), **{k:r.get(k, "") for k in COLUMNS}} for r in x["rows"])
        assert len(rows) == 2880
        for part in range(2):
            csv_file(rows[1440*part:1440*(part+1)], table("trials", 1+2*group+part), write)
    csv_file(checks, table("receipts"), write)
    if write:
        csv_file(times, table("times"), True)


def case_name(row):
    s = row["role"]
    return row["pair"], s ^ row["side"] if s != 2 else 2


def verify(data):
    active = data["panel"].startswith("gap")
    present = data["initial_l"] > EPS
    needed = set(COLUMNS[:11])
    if active:
        needed.update(COLUMNS[11:13])
        if present:
            needed.update(COLUMNS[-4:])
            for key in ("universal", "fixed", "adapt"):
                assert 0 < F(data[key]) < 1
            assert F(data["universal"]) <= F(data["fixed"]) <= F(data["adapt"])
            assert len(data["receipt"]) == 64
            if data["post_h"] < -EPS:
                needed.update(COLUMNS[13:15])
                assert data["site_h"] >= data["post_l"]
    assert needed == set(data)
    for k in ("initial", "final", "post", "site"):
        if k+"_l" in data:
            assert 0 <= data[k+"_h"]-data[k+"_l"] <= 500
    assert all(data[x] in (0, 1) for x in ("correct", "confident", "early"))
    assert not (data["early"] and data["confident"])
    assert not (data["correct"] and data["final_h"] < -EPS)


def records():
    source = {k: sha256((HERE/(k+".py")).read_bytes()).hexdigest() for k in SOURCES}
    profiles = {(r["mode"],int(r["seed"])):r["weights"] for r in read("rowload_fits")}
    checks = read("counternames_receipts")
    assert len({c["deck"] for c in checks}) == 1 and len(checks) == 60
    assert len({c["input"] for c in checks}) == 10
    assert len(list(table("trials").parent.glob("counternames_trials_*.csv"))) == 12
    allrows = []
    for group, (mode, seed) in enumerate(RUNS):
        loaded = []
        for part in range(2):
            with table("trials", 1+2*group+part).open(encoding="utf8", newline="") as file:
                for raw in csv.DictReader(file):
                    assert tuple(raw) == META+COLUMNS
                    assert raw["mode"] == mode and int(raw["seed"]) == seed
                    info = {k:(raw[k] if k in KEEP else int(raw[k])) for k in COLUMNS if raw[k]}
                    verify(info)
                    loaded.append(info)
        assert len(loaded) == 2880
        panels = []
        for p, panel in enumerate(PANELS):
            rows = loaded[288*p:288*(p+1)]
            for j, r in enumerate(rows):
                assert (r["panel"], r["pair"], r["side"], r["role"]) == (panel, j//6, j//3%2, j%3)
                assert all(r[k] == loaded[j][k] for k in ("initial_l","initial_h"))
                if p > 2:
                    assert r.get("universal") == loaded[576+j].get("universal")
            claim = checks[group*10+p]
            assert (claim["mode"], int(claim["seed"]), claim["panel"]) == (mode,seed,panel)
            assert claim["input"] == checks[p]["input"]
            assert p != 1 or claim["before"] == panels[0]["before"]
            panels.append(dict(panel=panel, rows=rows, **{k:claim[k] for k in ("before","after","input")}))
        stamp = signature(dict(weights=profiles[mode, seed], panels=panels,
                               scripts=source, deck=checks[0]["deck"]))
        assert all(r["forward"] == r["reverse"] == stamp for r in checks[group*10:group*10+10])
        allrows.extend(dict(mode=mode, seed=seed, **v) for v in loaded)
    return allrows


def view(rows, family):
    tags = {"previous": PANELS[2:6], "additional": PANELS[6:]}
    return [r for r in rows if r["panel"] in tags.get(family,(family,))]


def report(rows, mode, seed, family):
    subset = view(rows, family)
    losses = [v for v in subset if v["initial_l"] > EPS and v.get("post_h", 0) < -EPS]
    easy = [v for v in subset if "adapt" in v]
    gain = lambda v: F(v["adapt"])-F(v["fixed"])
    worth = [v for v in easy if gain(v) >= F(1, 100)]
    errs = [v for v in subset if not v["correct"]]
    good = [v for v in subset if v["correct"] and v["confident"]]
    groups = defaultdict(int)
    for v in good:
        groups[v["mode"],v["seed"],v["panel"],v["pair"]] += 1
    return dict(mode=mode, seed=seed, panel=family, trials=len(subset),
                admitted=sum(v["initial_l"] > EPS for v in subset),
                excluded=sum(v["initial_h"] < -EPS for v in subset),
                n=len(easy), strict=sum(gain(v)>0 for v in easy),
                material=len(worth), names=len({case_name(v) for v in worth}),
                max_gain=str(max((gain(v) for v in easy), default=F(0))),
                lost=len(losses), site_rescue=sum(v["site_l"] > EPS for v in losses),
                site_excluded=sum(v["site_h"] < -EPS for v in losses),
                errors=len(errs), excluded_errors=sum(v["final_h"] < -EPS for v in errs),
                accessible_errors=sum(v["final_l"] > EPS for v in errs),
                early=sum(v["early"] for v in subset),
                confidence=sum(v["confident"] for v in subset), correct=len(subset)-len(errs),
                joint=len(good), six=sum(s == 6 for s in groups.values()))


def verdict(lines):
    fresh = [t for t in lines if t["panel"] == "additional" and t["mode"] != "all"]
    assert len(fresh) == 6
    main = next(t for t in lines if t["panel"] == "additional" and t["mode"] == "all")
    ask = next(t for t in lines if t["panel"] == "reword" and t["mode"] == "all")
    assert main["trials"] == 6912 and ask["trials"] == 1728
    counts = dict(eligible=sum(v["n"] >= 4*144 for v in fresh),
                  low=sum(100*v["material"] < 3*v["n"] for v in fresh),
                  pooled=int(100*main["material"] < main["n"]),
                  positions=int(main["lost"] >= 144 and
                                20*(main["lost"]-main["site_excluded"]) <= main["lost"]),
                  blocked=int(main["errors"] >= 50 and
                              100*main["excluded_errors"] >= 65*main["errors"]),
                  available=int(ask["errors"] >= 50 and
                                100*ask["accessible_errors"] >= 65*ask["errors"]))
    counts["primary"] = int(counts["eligible"] == counts["low"] == 6 and counts["pooled"])
    return counts


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", type=Path)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--deck", action="store_true")
    args = cli.parse_args()
    if args.local:
        collect(args.local, args.write)
    data = records()
    if args.deck:
        from counternames_exam import inputs, dt
        rows, views = inputs()
        book = signature(rows)
        for c in read("counternames_receipts"):
            assert c["deck"] == book and dt.digest_array(views[c["panel"]]) == c["input"]
    output = []
    for mode, seed in RUNS+[("all", 0)]:
        items = [r for r in data if (r["mode"], r["seed"]) == (mode, seed) or mode == "all"]
        for panel in (*PANELS,"previous","additional"):
            info = report(items, mode, seed, panel)
            assert info == report(items[::-1], mode, seed, panel)
            output.append(info)
    csv_file(output, table("summary"), args.write)
    decision = verdict(output)
    csv_file([decision], table("decisions"), args.write)
    print(*output[-2:], decision, sep="\n")


if __name__ == "__main__":
    main()
