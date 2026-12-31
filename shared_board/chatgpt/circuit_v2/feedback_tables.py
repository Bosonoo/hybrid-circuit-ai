"""Recreate displays for the joint-feedback study using public tables only.

Use in addition to, not in place of, the certificate and source checks.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_count as public
import splitink_cases as c
import writeback_cases as w

SEEDS = (1, 2, 3)
NAMES = dict(null="Null", agree="Agree", vary="Vary", named="Named", implied="Implied")
MASK = ("None", "E", "W", "EW", "L", "EL", "WL", "EWL")
SHORT = {193051: "A", 507667: "B", 820993: "C"}


@lru_cache(None)
def data(name):
    return public.rows(*name.split("_")[::-1])


def subset(study, **fields):
    return [row for row in data(study)
            if all(str(value) == row[key] for key, value in fields.items())]


def single(study, **fields):
    row, = subset(study, **fields)
    return row


def pull(d, keys):
    return [int(d[k]) for k in keys.split()]


def total(group, keys):
    return [sum(int(row[k]) for row in group) for k in keys.split()]


def first(out):
    groups = []
    identity = []
    for seed, arm in product(SEEDS, ("null", *w.ARMS)):
        both = []
        for panel in c.PANELS:
            tag = dict(arm=arm, panel=panel, seed=seed)
            rec = single("writeback_summary", unit="pair", **tag)
            for label in ("0", "4"):
                check = single("twoinks_pairs", mask=label, **tag)
                assert int(check["possible"]) == int(rec["all"])
                assert int(check["before"]) == int(rec["joint"])
            both.append(rec)
        groups.append([seed, NAMES[arm], *pull(both[0], "first refer named redirect all"),
                       int(both[1]["all"])])
        if arm == "vary":
            rec = single("writeback_main", seed=seed)
            identity.append([seed, *pull(rec, "repairs spoils gain"),
                             rec["kept_refer"]+"/"+rec["prior_refer"],
                             rec["kept_name"]+"/"+rec["prior_name"],
                             *pull(rec, "primary controlled")])
    out["qordinary"], out["qcross"] = groups, identity
    out["qgains"] = [[int(rec["seed"]), *pull(rec, "before after repairs spoils")]
                     for rec in data("writeback_main")]
    swaps = []
    for panel in c.PANELS:
        for seed in SEEDS:
            tag = dict(arm="vary", panel=panel, seed=seed)
            original = single("twoinks_summary", **tag)
            hits = [int(single("twoinks_pairs", mask=i, **tag)["after"]) for i in range(8)]
            swaps.append(["Main" if panel == "onward" else "Other", seed, int(original["ordinary"]), *hits])
    out["qswaps"] = swaps
    out["qfull"] = []
    for seed in SEEDS:
        tag = dict(arm="vary", panel="onward", seed=seed)
        a = single("writeback_bounds", **tag)
        x = [single("twoinks_sweep", mask=b, **tag) for b in (4, 5, 7)]
        assert a["direct"] == x[0]["refer"]
        out["qfull"].append([seed, *pull(a, "direct local"), *pull(x[1], "refer three all_three"),
                             *pull(x[2], "refer three all_three")])
    out["qmask"] = [[MASK[m], *[int(r[3+m]) for r in swaps[:3]]] for m in range(8)]
    out["qexample"] = [[*w.HELD[i], *w.HELD[j][1:]] for i, j in w.exams()["onward"][:2]]
    assert out["qexample"] == [[0,2,1,4,2], [0,13,18,4,19]]


def breakdown(out):
    first = {"onward": [], "next": []}
    details = []
    action, error, limits, geometry = [], [], [], []
    for table, seed in c.jobs():
        key = SHORT[table]+str(seed)
        for p in c.PANELS:
            tag = dict(table=table, seed=seed, arm="vary", panel=p)
            x = single("splitink_gates", **tag)
            z = single("splitink_ordinary", **tag)
            neutral = single("splitink_ordinary", **(tag | dict(arm="agree")))
            assert x["ordinary"] == z["complete"]
            first[p].append([key, int(x["n"]), int(neutral["complete"]),
                             *pull(x, "ordinary joint1 joint4 joint5 joint7 contrast")])
            if p == "next":
                continue
            details.append([key, *pull(z, "pairs firstpair refpair namedpair redirectpair complete"),
                            *pull(x, "size half")])
            controls = [single("splitink_add", **tag, control=b) for b in ("A", "B")]
            assert all(d["old"] == x["joint5"] for d in controls)
            action.append([key, int(x["joint5"]), *pull(controls[0], "new repaired spoiled top"),
                           *pull(controls[1], "new repaired spoiled top"), int(controls[0]["choices"])])
            margins = [single("splitink_margins", **tag, control=b) for b in ("A", "B")]
            error.append([key]+[f'{int(d[k])/int(d["histories"])/1e6:.3f}'
                                for d in margins for k in ("signed", "absolute")]
                         + [f'{int(d["absolute"])/int(d["scale"]):.3f}' for d in margins])
            equal, separate, free = [single("scorecone_best", scope="double", mode=j, **tag)
                                     for j in ("equal", "separate", "free")]
            assert free["n"] == x["joint5"] and free["A"] == free["exact"] == controls[0]["kept"]
            limits.append([key, *pull(free, "n A"), int(equal["best"]), int(separate["best"]),
                           *pull(free, "best local single")])
            diag = single("scorehull_summary", **tag)
            geo = single("scorefield_summary", **tag)
            assert diag["old_miss"] == diag["certificate"] == geo["n"]
            assert int(diag["n"]) == 2*int(x["joint5"])
            assert fmt(geo["tau_med_lo"]) == fmt(geo["tau_med_hi"])
            assert fmt(geo["share_med_lo"]) == fmt(geo["share_med_hi"])
            geometry.append([key, *pull(diag, "n old_miss"), *pull(geo, "greater100"),
                             *[fmt(d[k]) for d, k in ((diag,"D_mid"), (geo,"tau_med_lo"),
                                                      (geo,"share_med_lo"))]])
    out["qrep"], out["qsecond"] = first.values()
    out["qbreak"] = details
    out["qadd"] = action
    out["qerrors"] = error
    out["qmax"] = limits
    out["qgeometry"] = geometry
    out["qstairs"] = [sum(r[i] for r in limits) for i in range(1, 8)]
    out["qint"] = [[r[0], r[1], r[3], r[5], r[6], r[8]] for r in first["onward"]]


def fmt(q):
    return "—" if q == "NA" else f"{float(F(q)):.5f}"


def outward(value, sign):
    n = -sign*((-sign*value*10**9)//1)
    return f"{n//10**9}.{n%10**9:09d}"


def contrast(out):
    controls = []
    additional = []
    for p, a in product(c.PANELS, c.MODELS):
        tag = dict(panel=p, arm=a)
        key = ["Main" if p == "onward" else "Other", NAMES[a]]
        group = subset("scorecone_best", **tag, scope="double", mode="free")
        compared = subset("splitink_changes", **tag, before="4", after="5")
        assert len(group) == len(compared) == 9
        controls.append(key + total(compared, "n old repaired spoiled new") +
                        total(group, "A best local single"))
        second = subset("splitink_changes", **tag, before="5", after="7")
        assert len(second) == 9
        additional.append(key+total(second, "n old new repaired spoiled"))
    out["qcontrol"] = controls
    out["qextra"] = additional
    out["qspread"] = []
    out["qcases"] = []
    pts = []
    for p, a in product(c.PANELS, ("agree","vary")):
        key = ["Main" if p == "onward" else "Other", NAMES[a]]
        geo = single("scorefield_summary", arm=a, panel=p, table="all", seed="all")
        old = single("scoreangle_summary", arm=a, panel=p, table="all", seed="all")
        orig = subset("scorehull_queries", arm=a, panel=p, old=0)
        assert len(orig) == int(geo["n"]) == int(old["kept"])
        d = median([F(r["D"]) for r in orig])
        span = [F(geo[k]) for k in ("tau_med_lo","tau_med_hi")]
        out["qspread"].append(key+[len(orig), fmt(d), f'{float(F(old["tau_med_lo"])):.7f}',
                                  outward(span[0], -1),outward(span[1], 1),fmt(geo["share_med_lo"])])
        out["qcases"].append(key+pull(geo, "n greater10000 greater1000 greater100 greater10 greater2"))
        if a == "vary" and p == "onward":
            for item in orig:
                candidate = single("scorefield_individual", **{j: item[j] for j in
                                   ("panel", "arm", "table", "seed", "j")})
                n = int(item["table"])
                pts.append([SHORT[n]+item["seed"], int(item["j"]), item["D"],
                            candidate["tau_lo"], candidate["tau_hi"]])
    out["qpoints"] = sorted(pts)
    out["qold"] = [[tag, count] for tag, count in
        [("References", len(pts)), ("Pairs",len({(e[0],e[1]//2) for e in pts}))]]


def worked(out):
    import splitink_count as s
    import scorehull as h
    tag = dict(table=193051, seed=1, arm="vary", panel="onward", j=11)
    first_id = out["qpoints"][0][:2]
    assert first_id == ["A1", 11]
    current = single("scorehull_matrix", **tag)
    d = single("scorehull_queries", **tag)
    raw = single("splitink_items", **tag)
    field = single("scorefield_individual", **tag)
    angles = single("scoreangle_faces", **tag)
    original = single("scorehull_queries", **tag)
    assert int(current["goal"]) == 2 and d["certified"] == "1"
    cards = c.questions(193051, "onward")
    out["qjourney"] = [list(cards[v]) for v in (11, 10)]
    values = s.decode(raw["paths"])
    out["qdecision"] = [[k, *values[i], f'{int(raw["d"+k])/1e6:.3f}']
                        for i, k in enumerate(c.MASKS)]
    order = [j for j in range(23) if j != 2]
    ids = pull(current, "r0 r1 r2 r3")
    rows = [[int(current[f"x{i}_{j}"]) for j in range(4)] for i in ids]
    weights = h.minor_weights(rows)
    assert all(w > 0 for w in weights)
    assert all(sum(w*v[j] for w, v in zip(weights, rows, strict=True)) == 0 for j in range(3))
    assert all(v[3] > 0 for v in rows)
    scales = [sum(map(abs, row[:3])) for row in rows]
    total_weight = h.m.linear(weights, scales)
    out["qfour"] = [[order[k], *[f"{x/scale:.5f}" for x in v[:3]],
                     f"{w*scale/total_weight:.5f}", "+"]
                    for k, v, scale, w in zip(ids, rows, scales, weights, strict=True)]
    out["qwitness"] = [str(field[x]) for x in ("tau_lo","tau_hi")] + [
        original["D"], original["L"], str(F(int(angles["lo"]), 2**96))]


def deck_footprints(out):
    numbers = []
    for k in [0, *SHORT]:
        if k:
            table = c.deck(k)[1]
            selected = c.exams(k)
        else:
            table, selected = w.HELD, w.exams()
        row = [SHORT.get(k, "First")]
        for panel in c.PANELS:
            journeys = selected[panel]
            begin, end = [set(side) for side in zip(*journeys, strict=True)]
            row.extend([len(journeys)//2, len(begin), len(end), len(begin|end)])
            assert all(0 <= j < len(table) == 114 for j in begin|end)
        assert not set(selected["onward"]) & set(selected["next"])
        numbers.append(row)
    out["qtrips"] = numbers


def norm(value):
    if isinstance(value, list):
        return list(map(norm, value))
    text = str(value)
    return text.replace("−", "-").replace(",", "") if text[0] in "−0123456789" else text


def build():
    out = {}
    first(out)
    breakdown(out)
    contrast(out)
    worked(out)
    deck_footprints(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    options = parser.parse_args()
    dataset = build()
    if not options.check:
        print(json.dumps(dataset, sort_keys=True))
        return
    meta = json.loads(options.check.read_bytes())
    found = set()
    for key, obj in meta.items():
        for name, table in obj.get("support", {}).items():
            assert norm(dataset[name]) == norm(table), name
            found.add(name)
        declared = obj.get("checked")
        if not declared:
            continue
        field = "data" if "heads" in obj else "values"
        assert norm(dataset[declared]) == norm(obj[field]), key
        found.add(declared)
    assert found == set(dataset), sorted(set(dataset)-found)
    print(len(found), "display data blocks matched")


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    main()
