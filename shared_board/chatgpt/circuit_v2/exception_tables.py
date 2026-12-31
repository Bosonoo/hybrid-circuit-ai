"""RULEPATCH supplement. Reconstruct the displays and stronger finite bounds.

No learning or external inputs. The matched comparison with the older intact
fits, casewise maxima, extrema across controls and local ceilings are descriptive
after the original scores. Run in a public source subset or in the repository.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rulepatch_cases as task
import factortable_layout as layout
import exception_sources


def pct(n, d):
    assert 0 <= n <= d and d > 0
    return f"{n*100/d:.2f}"


def tag(t, s):
    return "ABC"[task.TABLES.index(t)] + str(1+task.STARTS.index(s))


def unpack(row):
    values = {}
    for k, v in row.items():
        if k in {"seed", "table", "step", "decay"}:
            values[k] = int(v)
        elif k in {"split", "arm", "mode", "source", "panel", "assignment"}:
            values[k] = v
    return values


def index(table, fields):
    out = {}
    for row in layout.load(table):
        v = unpack(row)
        key = tuple(v[k] for k in fields.split())
        assert key not in out
        out[key] = row
    return out


def locate(t, s, step, suffix="", split="physical"):
    return t, s, step, int(not suffix), split


def ceilings(t, x, y, truth):
    """Relax the source constraint all the way to one choice per target.

    Ordered pairs here need not occur in a perfect matching. Supply any
    monitoring prefix for the given row and any other for the given column.
    Both networks get the same two inputs in the first test. The second
    relaxation lets them choose separately. No target is a source.
    """
    monitors = task.full(t)[300:415]
    assert len(monitors) == 115 and len(x) == len(y) == len(monitors)**2
    reachable = [set() for _ in range(3)]
    for j, (a, b, v) in enumerate(truth):
        for i, (r, c, _) in enumerate(monitors):
            if r != a:
                continue
            for k, (m, n, _) in enumerate(monitors):
                if n != b:
                    continue
                assert i != k and c != b and m != a
                pos = i*115+k
                for d, hit in enumerate((x[pos] == y[pos] == v, x[pos] == v, y[pos] == v)):
                    if hit:
                        reachable[d].add(j)
    both, one, two = reachable
    assert both <= one & two
    return len(both), len(one & two), len(one), len(two)


def historic():
    ordinary = index("runs","table seed step arm split")
    prior = index("trans_scores","table seed step arm split")
    tickets = index("tickets", "table seed step arm")
    aligned = index("rulepatch_tickets", "table seed step arm")
    for t, s in product(task.TABLES, task.STARTS):
        for arm in task.ARMS:
            eq = aligned[t,s,0,arm]["model"] == tickets[t,s,0,"rule"]["model"]
            assert eq
    scores = {}
    for t, s, arm, step in product(task.TABLES, task.STARTS, ("rule", "permute"), task.TIMES):
        key = t, s, step, arm, "physical"
        q = ordinary[key]
        assert q["model"] == tickets[key[:4]]["model"]
        got = layout.decode(q["reserved"], 114)
        n = sum(u == v for u, (_, _, v) in zip(got, task.full(t)[415:], strict=True))
        scores[t,s,arm,step] = n, int(prior[key]["r_med"])
    return scores


def histogram(rows, stats):
    n = int(stats["matchings"])
    assert len(rows) == len({(x, y) for x, y, _ in rows})
    assert sum(p for x, y, p in rows) == n > 0
    assert all(0 <= x <= 23 and 0 <= y <= 114 and p > 0 for x, y, p in rows)
    for idx, name in enumerate(("x", "y")):
        values = sorted((z[idx], z[2]) for z in rows)
        acc = 0
        for value, mass in values:
            acc += mass
            if 2*acc >= n:
                break
        a, b = values[0][0], values[-1][0]
        assert (a, value, b) == tuple(int(stats[name+"_"+v]) for v in ("min", "med", "max"))
        assert sum(u*p for u, p in values) == int(stats[name+"_sum"])
    assert int(stats["passed"]) == sum(p for x,y,p in rows if x >= 18 and y >= 103) == 0
    assert int(stats["x0"]) == 23 and int(stats["u0"]) == 277 and int(stats["y0"]) < 103
    return n


def build():
    verified, _ = exception_sources.analyse()
    old = historic()
    main = "table seed step decay split"
    scores = index("rulepatch_scores", main+" mode")
    panel = index("rulepatch_cuts", main+" panel")
    err = index("rulepatch_errors", main+" assignment source")
    diff = index("rulepatch_changes", main+" panel")
    hist, stripes = defaultdict(list), defaultdict(list)
    for row in layout.load("rulepatch_hist"):
        v = unpack(row)
        key = tuple(v[k] for k in (main+" mode").split())
        hist[key].append(tuple(int(row[s]) for s in ("x","y","matchings")))
    assert set(hist) == set(scores) and len(scores) == 288
    for k, a in scores.items():
        histogram(hist[k], a)
    for row in layout.load("rulepatch_letters"):
        v = unpack(row)
        g = stripes[v["table"],v["seed"],v["step"],v["arm"],v["split"]]
        assert int(row["stripe"]) == len(g)
        g.append(row["choices"])
    runs = index("rulepatch_runs", "table seed step arm split")
    assert set(runs) == set(stripes) and len(runs) == 144
    assert all(task.signature(stripes[k]) == r["digest"] for k, r in runs.items())
    out = defaultdict(list)
    for row in layout.load("cleargrid"):
        assert int(row["errors"]) == int(row["period"]) == 23
        out["oclear"].append(["ABC"[task.TABLES.index(int(row["table"]))],
              row["version"].capitalize(), row["axis"].capitalize(),
              *[int(row[name]) for name in ("flags","certified","first","additional","passes")]])
    assert len(out["oclear"]) == 12
    for t in task.TABLES:
        at, a, b, attempts = task.assignment(t)
        if t == task.TABLES[0]:
            for i,u,v in zip(at,a,b,strict=True):
                out["oassignment"].append([i,*task.full(t)[i],u,v])
        out["ogrid"].append(["ABC"[task.TABLES.index(t)], t, attempts,
             int(scores[locate(t,task.STARTS[0],32000)+("paired",)]["matchings"])])
    for step in task.TIMES:
        end = step//1000
        for t,s in product(task.TABLES, task.STARTS):
            name = tag(t,s)
            ref = locate(t,s,step)
            def score(arm="paired", suffix="", split="physical"):
                return scores[locate(t,s,step,suffix,split)+(arm,)]
            primary = score()
            def nums(row, fields):
                return [int(row[k]) for k in fields.split()]
            a, b = score("left"), score("right")
            x = nums(primary, "x_min x_med x_max")
            y = nums(primary, "y_min y_med y_max")
            out["opair"].append([name,end,*x,int(primary["y0"]),*y])
            controls = [score("paired",q,w) for q,w in (("", "random"), ("0","physical"),
                                                            ("0","random"))]
            control_high = [int(k["x_max"]) for k in controls]
            assert verified[ref][0] == x[0]
            out["oparts"].append([name,end,x[0],verified[ref][1],
                                  int(score("strict")["x_min"]),*control_high,
                                  max(int(score("strict", q, w)["x_max"])
                                      for q,w in (("", "random"), ("0","physical"), ("0","random")))])
            # Favor each control with its best matching. The principal
            # comparison must withstand its own least favorable one.
            assert x[0] >= verified[ref][1] > max(control_high)
            n = int(primary["matchings"])
            density = hist[ref+("paired",)]
            passing = sum(p for i,j,p in density if i >= 18)
            best = max(j for i,j,p in density if i >= 18)
            out["otrade"].append([name,end,passing,pct(passing,n),best,y[2],
                                     max(i for i,j,p in density if j==y[2])])
            old_n, old_med = old[t,s,"rule",step]
            bad_n, bad_med = old[t,s,"permute",step]
            out["obefore"].append([name,end,old_n,old_med,bad_n,bad_med,
                                    int(a["y0"]),int(b["y0"]),int(primary["y0"])])
            out["osingle"].append([name,end,int(a["x_med"]),int(b["x_med"]),x[1],
                                   int(a["y_max"]),int(b["y_max"]),y[2]])
            u = panel[ref+("unchanged",)]
            p = panel[ref+("exceptions",)]
            r = panel[ref+("reserved",)]
            for z in (p,r,u):
                assert int(z["eligible"]) <= int(z["observations"])
            out["ocopy"].append([name,end,int(p["eligible_cells"]),
                  pct(int(p["eligible"]),int(p["observations"])),
                  pct(int(p["eligible_hits"]),int(p["eligible"])),
                  pct(int(p["eligible_hits"]),int(p["observations"])),
                  pct(int(u["hits"]),int(u["observations"])),
                  pct(int(r["eligible_hits"]),int(r["eligible"]))])
            pair = [err[ref+(arm,"exchange")] for arm in ("left","right")]
            labels = [sum(int(row[k]) for row in pair) for k in ("own","rival","rule","other","ties")]
            assert sum(labels) == 46*n
            out["olabel"].append([name,end,*[pct(num,46*n) for num in labels],
                                  pct(int(p["hits"]),23*n)])
            ax = [layout.unpacked(stripes[t,s,step,arm,"physical"],115**2)
                  for arm in ("left","right")]
            ceiling, independent, u1, u2 = ceilings(t,*ax,task.full(t)[415:])
            local = 114-int(r["never"])
            assert y[0] >= int(r["always"]) and y[2] <= local <= ceiling <= independent
            assert independent <= min(u1,u2)
            assert verified[ref][2:] == (local, ceiling, independent)
            out["oceiling"].append([name,end,y[2],local,ceiling,independent,u1,u2])
            if end == 32:
                early = scores[locate(t,s,8000)+("paired",)]
                d = []
                for label in ("exceptions","reserved"):
                    z = diff[ref+(label,)]
                    repaired, lost = nums(z,"repaired lost")
                    col = ("x" if label=="exceptions" else "y")+"_sum"
                    assert repaired-lost == int(primary[col])-int(early[col])
                    d.extend([pct(v,int(z["observations"])) for v in (repaired,lost)])
                out["omove"].append([name,int(early["y_max"]),y[0],*d])
            # A small exact histogram used to illustrate the coupling.
            if t==task.TABLES[0] and s==task.STARTS[0]:
                out["oheat"].extend([[end,i,j,k] for i,j,k in sorted(density)])
    for step in task.TIMES:
        for decay, split in product((1,0),("physical","random")):
            group = [row for (t,s,l,d,p,m), row in scores.items()
                     if (l,d,p,m) == (step,decay,split,"paired")]
            assert len(group) == 9
            z = [step//1000,"On" if decay else "Off","State" if split=="physical" else "Random"]
            for k in ("x_med","y_med"):
                v = [int(r[k])for r in group]
                z.extend((min(v),max(v)))
            z.append(max(int(r["y_max"]) for r in group))
            out["osummary"].append(z)
    gates = list(layout.load("rulepatch_summary"))
    assert len(gates) == 6 and all(row[k] == '0' for row in gates for k in
        ("median_g","median_over_random","median_over_zero","access","partition","training","all_ok"))
    assert len(list(layout.load("rulepatch_shared"))) == 24
    assert all(int(r["all_three"]) == 0 for r in layout.load("rulepatch_shared"))
    return dict(out)


def norm(value):
    if isinstance(value, list):
        return list(map(norm, value))
    text = str(value)
    return text.replace("−", "-").replace(",", "") if text[0] in "−0123456789" else text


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
