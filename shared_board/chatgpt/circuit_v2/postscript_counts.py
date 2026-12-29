"""POSTSCRIPT. Recount archived labels without opening transcripts or running models.

The form, exact prefix length and token-level observations are archived
measurements. Hashes link the anonymous rows to both parent studies. They do
not let this verifier reproduce a sentence, a judgement or a checkpoint.
"""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hemstitch_cases import pin
from loom_counts import rows

METRICS = ("need","use","effect","finish","later","whole","internal","facts")
COUNTS = (*METRICS,"note","empty","other_short","five","end","raw_end","via_end",
          "masked","ends_here","continued")
PAIRS = {"four":"early", "scatter":"crowded"}
NORMAL = ("recent","remote")
CROSS = (*NORMAL,"writer","association")
ARMS = ("balance","register","source","cross")
INDICES = range(48,96)


def index(data, fields):
    result = {}
    for r in data:
        key = tuple(r[k] for k in fields)
        if key in result:
            raise ValueError("duplicate observation", key)
        result[key] = r
    return result


def sources():
    """Validate each parent's original per-run item receipt before joining."""
    data = {}
    for study in ("cargolive","hawser"):
        items = list(rows("items",study))
        runs = list(rows("runs",study))
        assert len({(v["seed"],v.get("arm","cross")) for v in runs}) == len(runs)
        used = 0
        for run in runs:
            seed, arm = run["seed"], run.get("arm","cross")
            group = [r for r in items if r["seed"] == seed and (arm == "cross" or r["arm"] == arm)]
            assert pin(group) == run["items"]
            used += len(group)
        assert used == len(items)
        data[study] = index(items, ("seed","arm","panel","j"))
    return data


def check_item(r, data):
    i,a,p,c,j = (r[k] for k in ("seed","arm","pair","condition","j"))
    if a == "cross":
        parent = data["hawser"][i,c,p,j]
    else:
        panel = p if c == "recent" else PAIRS[p]
        parent = data["cargolive"][i,a,panel,j]
    assert all(r[x] == parent[x] for x in (*METRICS,"words"))
    assert (r["reply"],r["proposed"],r["end"]) == (parent["response"],parent["attempt"],parent["done"])
    assert -1 <= r["form"] < 8 and r["note"] == int(r["form"] >= 0)
    assert all(r[k] in (0,1) for k in ("note","empty","other_short","five","end","raw_end","via_end"))
    t, n = r["first_period"], r["pieces"]
    assert n >= 0 and (t == -1 or 1 <= t <= n)
    assert r["before"] == int(t < 0) and r["continued"] == int(0 < t < n)
    assert r["ends_here"] == int(t == n and r["end"])
    assert r["empty"] == int(n == 0)
    assert r["other_short"] == int(n > 0 and not r["note"] and r["words"] <= 12)
    if r["note"]:
        assert t == n and not r["five"]


def changes(u,v,z):
    """The published common prefix is an input. Check its bounds and consequences."""
    prefix = z["prefix"]
    a,b = u["pieces"],v["pieces"]
    assert 0 <= prefix <= min(a,b)
    same = u["reply"] == v["reply"]
    assert same == (prefix == a == b)
    t = u["first_period"]
    return dict(same=int(same), shorter_prefix=int(b < a and prefix == b),
                different_start=int(not same and prefix == 0),
                shared_period=int(0 < t == v["first_period"] and t <= prefix),
                selected=int(all(x[k] for x in (u,v) for k in ("internal","facts","later"))),
                lost=int(u["effect"] > v["effect"]), repaired=int(v["effect"] > u["effect"]),
                new=int(u["note"] < v["note"]), gone=int(u["note"] > v["note"]))


def twice(group):
    return int(2*median(r["words"] for r in group)) if group else -1


def paired(triples, select):
    sample = [(a,b,z) for a,b,z in triples if not select or z["selected"]]
    lost = [(a,b,z) for a,b,z in sample if z["lost"]]
    counts = {k:sum(z[k] for a,b,z in sample)
              for k in ("new","gone","lost","repaired","same","different_start","shared_period")}
    results = dict(n=len(sample),**counts)
    for name, column in (("old",0),("new",1)):
        results[name+"_effect"] = sum(t[column]["effect"] for t in sample)
        results[name+"_twice"] = twice([t[column] for t in sample])
    results.update(note_loss=sum(b["note"] for a,b,z in lost),
                   lost_before_twice=twice([a for a,b,z in lost]),
                   lost_after_twice=twice([b for a,b,z in lost]),
                   new_note_loss=sum(z["new"] for a,b,z in lost),
                   prefix_loss=sum(z["shorter_prefix"] for a,b,z in lost),
                   stop_loss=sum(b["raw_end"] for a,b,z in lost),
                   end_loss=sum(b["via_end"] for a,b,z in lost))
    return results


def verify():
    data = sources()
    dims = ("seed","arm","pair","condition")
    tables = {}
    for k, extra in (("items",("j",)),("changes",("j",)),("summary",()),("paired",("selection",))):
        tables[k] = index(rows(k,"postscript"), dims+extra)
    items, delta = tables["items"],tables["changes"]
    totals, contrasts = tables["summary"],tables["paired"]
    seeds = sorted({key[0] for key in items})
    assert seeds
    for i in seeds:
        for a in ARMS:
            for p in PAIRS:
                for c in CROSS if a == "cross" else NORMAL:
                    key = (i,a,p,c)
                    group = [items[key+(j,)] for j in INDICES]
                    for r in group:
                        check_item(r,data)
                        if a == "cross" and c in NORMAL:
                            assert dict(r,arm="register") == items[i,"register",p,c,r["j"]]
                    stats = {k:sum(r[k] for r in group) for k in COUNTS}
                    assert dict(zip(dims,key),**stats,n=len(group),twice_median=twice(group)) == totals[key]
                for name in ("delay","writer","association") if a == "cross" else ("delay",):
                    begin,end = NORMAL if name == "delay" else ("remote",name)
                    key = (i,a,p,name)
                    triples = []
                    for j in INDICES:
                        u,v = items[i,a,p,begin,j],items[i,a,p,end,j]
                        z = delta[key+(j,)]
                        assert dict(zip(dims,key),j=j,prefix=z["prefix"],**changes(u,v,z)) == z
                        triples.append((u,v,z))
                    for opt in (0,1):
                        assert dict(zip(dims,key),selection=opt,**paired(triples,opt)) == contrasts[key+(opt,)]
    assert [len(tables[k]) for k in ("items","changes","summary","paired")] == [
        len(seeds)*n for n in (960,576,20,24)]
    return tables


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("python -I -B postscript_counts.py")
    print("POSTSCRIPT", {k:len(v) for k,v in verify().items()})
