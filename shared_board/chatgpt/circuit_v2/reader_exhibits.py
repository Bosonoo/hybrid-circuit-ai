"""Construct the article's reader tables and positive-gain plot from public evidence.

Python standard library only. The --check argument compares numeric cells and
the plotted observations to the editable manuscript. Source grading is separate.
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import argparse
import csv
import json
import sys

HERE = Path(__file__).resolve().parent
# Register only this script directory, including with python -I.
sys.path.insert(0, str(HERE))
MODES = ("both","local")
NAMES = ("Simultaneous","Sequential")
RUNS = [(m,str(i)) for m in MODES for i in (1,2,3)]
BOTH = ("all","0")


def read(name):
    with (HERE/"metrics"/(name+"_001.csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def get(rows, condition, **needs):
    keep = [r for r in rows if (r["mode"],r["seed"]) == condition
            and all(r[k] == v for k,v in needs.items())]
    assert len(keep) == 1, (condition,needs)
    return keep[0]


def lab(c, total="All fits"):
    return total if c == BOTH else NAMES[MODES.index(c[0])]+" "+c[1]


def pick(row, columns):
    return [int(row[k]) for k in columns.split()]


def summarise(rows):
    return [sum(c) for c in zip(*[r[1:] for r in rows])]


def small(v):
    return format(float(F(v)), ".5f").lstrip("0")


def examples():
    p = [F(2,3), F(1,3), F(0)]
    rows = []
    for i,name in enumerate(("First","Second")):
        D = [F(1,576)+F(1,48)*((j == i)-p[i]+2*(j==2)) for j in range(3)]
        t = (1+sum(D))/4
        assert min([t]+[t-z for z in D]) > 0
        rows.append([name]+[f"{int(576*z)}/576" for z in D+[sum(x*y for x,y in zip(p,D))]])
    costs = []
    for j in (1,2,3,4):
        alpha = [max(0, 2*min(1,F(j,s))-1) for s in range(1,9)]
        costs.append([j]+[str(F(1)/a) if a else "∞" for a in alpha])
    return dict(construct=rows,subfactor=costs)


def trained():
    runs = read("rowload_fits")
    assert len(runs) == 6 and len({v["prompt"] for v in runs}) == 1
    seeds = []
    for i in (1,2,3):
        f,s = (get(runs,(m,str(i))) for m in MODES)
        assert f["schedule"] == s["schedule"] and f["start"] == s["start"]
        assert all(r["forward"] == r["reverse"] for r in (f,s))
        seeds.append([i]+[r[k][:10] for r,k in [(f,"start"),(f,"schedule"),(f,"weights"),(s,"weights")]])
    co = read("coattain_summary")
    pw = read("polywrite_summary")
    actions = read("rowload_action")
    u,actual,behavior = [],[],[]
    for c in RUNS:
        u.append([lab(c), *pick(get(co,c), "n support_one shared tied adapt_over_fixed extra_material")])
        actual.append([lab(c), *pick(get(pw,c), "n blind_p after_p observed_p fragile after_n help")])
        a,b,d = (get(actions,c,panel=k) for k in ("plain","delay","ask"))
        behavior.append([lab(c), *[int(r["correct"]) for r in (a,b,d)],
                         *pick(b,"early permission joint groups")])
    for series in (u,actual,behavior):
        series.append([lab(BOTH)]+summarise(series))
    return dict(checkfit=seeds, u=u, actual=actual, behavior=behavior)


def timing():
    trial = read("coattain_trials")
    positive = []
    improvements = []
    for r in trial:
        b,f,a = (F(r[k]) for k in ("base","fixed","adapt"))
        assert b <= f <= a
        improvements.append((b,f,a))
        if a>f:
            positive.append([r["mode"], *pick(r, "seed pair side role"), float(a-f)])
    assert len(positive) == 53
    print("Eligible",len(trial),"medians",*[str(float(median(col))) for col in zip(*improvements)])
    for bound in (F(1,100),):
        counts = Counter((f-b>=bound,a-f>=bound,a-b>=bound) for b,f,a in improvements)
        print("Threshold",bound,"F minus base, A minus F, A minus base",sorted(counts.items()))
    return sorted(positive)


def followups():
    costs = read("spellrange_summary")
    maxima = []
    cn = read("counternames_summary")
    crossed = []
    for c in RUNS+[BOTH]:
        p,q = (get(costs,c,family=k) for k in ("observed","possible"))
        maxima.append([lab(c,"Total or max"), int(q["n"]), int(p["material"]),
                       *pick(q,"strict material ten"), small(q["max_gain"]), small(q["max_ratio"])])
        line = get(cn,c,panel="additional")
        crossed.append([lab(c,"Total"), *pick(line,"n strict material lost site_rescue correct confidence joint")])
    messages = []
    for j,name in enumerate(("Dog","Trees","Light","Basket","Birds","Flag","Cat","Bell")):
        r = get(cn,BOTH,panel="gap"+str(j))
        messages.append([name,*pick(r,"strict material"),small(r["max_gain"]),
                         *pick(r,"lost errors excluded_errors early joint six")])
    return dict(maxima=maxima,crossnames=crossed,crossmsgs=messages)


def inverse():
    rows = read("heavyrows_main")
    main = []
    for j in ("0","25","50","75"):
        x = [r for r in rows if r["source"]=="reader" and r["percent"]==j]
        assert len(x) == 6
        main.append(["0" if j=="0" else "."+j]+
                    [sum(int(r[c]) for r in x) for c in ("bound_two","three","improved","lower","actual")])
    thin = []
    sparse = read("heavyrows_overview")
    for k,name in (("random","Pseudorandom"),("ranked","Ranked")):
        line = [name]
        for n in (0,1,2,3,4,8,16,32):
            sub = [r for r in sparse if r["kind"]==k and r["percent"]=="25" and int(r["budget"])==n]
            assert len(sub) == 6
            line.append(sum(int(t["lost"]) for t in sub))
        thin.append(line)
    return dict(inv=main,sparse=thin)


def restriction():
    prices = read("sourcehull_costs")
    out = []
    for k in sorted({p["factor"] for p in prices},
                    key=lambda v:(1,0) if v=="inf" else (0,F(v))):
        rows = [p for p in prices if p["factor"]==k]
        assert all(int(p["above"]) == 0 for p in rows)
        out.append(["∞" if k=="inf" else k,len(rows),
                    sum(int(p["n"]) for p in rows),
                    sum(int(p["strict"]) for p in rows),
                    sum(F(p["largest"])>1 for p in rows),
                    small(max(F(p["largest"]) for p in rows))])
    return {"sourcecost":out}


def positive_margin():
    records = read("budgetread_bounds")
    data = []
    for r in read("budgetread_summary"):
        c = [v for v in records if (v["mu"],v["b"])==(r["mu"],r["b"])]
        gaps = sorted(F(v["gap"]) for v in c)
        assert len(gaps) == 144
        high = 1/(1+F(r["b"]))
        floor = F(r["mu"])
        assert all(F(v["theta"])==high and F(v["low"])==high-F(v["gap"]) for v in c)
        maximum = high-floor/(1+floor)
        counts = [gaps.count(0),sum(v>0 for v in gaps),sum(v>=F(1,10) for v in gaps),
                  gaps.count(maximum)]
        assert counts==pick(r,"zeros positive tenth full")
        data.append([r["mu"],r["theta"],*counts,str(max(gaps))])
    markers = read("rowbudget_counts")
    outs = read("rowbudget_obstructions")
    s = []
    for r in markers:
        if r["min_rows"]=="3":
            m = [q for q in outs if (q["pair"],q["role"])==(r["pair"],r["role"])]
            cap = max(F(v["midpoint"]) for v in m)
            n,k = pick(r,"supports survive")
            assert k == len(m)
            s.append([r["pair"]+" / "+r["role"],n,n-k,k,str(cap)])
    return {"floor":data, "lines":s}


def continuous():
    records = read("losspack_bounds")
    summary = []
    for r in read("losspack_summary"):
        c = [v for v in records if v["mu"]==r["mu"]]
        assert len(c)==int(r["pairs"])==144
        lower = [F(v["lower"]) for v in c]
        upper = [F(v["high"]) for v in c]
        assert all(l<=u for l,u in zip(lower,upper))
        exact = sum(int(v["equal"]) for v in c)
        improved = sum(l>F(v["prior"]) for l,v in zip(lower,c))
        assert exact==int(r["equal"]) and improved==int(r["improved"])
        stats = [median(lower),max(lower),max(upper)]
        assert stats==[F(r[key]) for key in ("median","maximum","max_upper")]
        summary.append([r["mu"],exact,improved,*map(str,stats)])
    data = []
    gained = 0
    for v in read("gapcurve_extrema"):
        n,person,role = pick(v,"idx pair role")
        assert n==3*person+role
        a,b,c = pick(v,"a b c")
        lo,hi = pick(v,"lower_ppt upper_ppt")
        result = "0" if not hi else format(F(lo,10**12),".9f").lstrip("0")
        if hi:
            assert hi==lo+1 and format(F(hi,10**12),".9f").lstrip("0")==result
        q, = [r for r in records if r["mu"]=="1/4" and pick(r,"pair role")==[person,role]]
        assert q["closed"]=="0"
        assert F(q["lower"])<=F(lo,10**12)<=F(hi,10**12)<=F(q["high"])
        gained += int(F(lo,10**12)>F(q["prior"]))
        data.append([str(n),a,b,c,v["begin"],*pick(v,"spans leaves"),result])
    assert len(data)==5 and gained==4
    return {"packing":summary,"roots":data}


def all_changed():
    import samefloor as match
    from allrival import score
    raw = read("allrival_packing")
    c = Counter((a["words"],a["cap"],a["t"],a["u"],a["lower"]) for a in raw)
    counts = []
    for (k,s,t,u,g),total in sorted(c.items()):
        if int(k):
            assert score(F(t),F(u))==F(g)
            assert F(t)==F(1,2) and F(u)==F(1,2*int(s))
        counts.append([k,s,total,t if int(k) else "–",u if int(k) else "–",g if int(k) else "–"])
    assert sum(p[2] for p in counts)==144
    assert all(r["closed"]=="1" for r in raw if r["words"]!="0")

    regraded,decisions = match.grade([match.readback(j) for j in range(1,7)],*match.load())
    saved = read("samefloor_summary")
    assert [{k:str(v) for k,v in z.items()} for z in regraded]==saved
    study = []
    for r in [*RUNS,BOTH]:
        v = get(saved,r)
        study.append([lab(r),*pick(v,"nonempty single eligible strict tenth above below")])
    items = [x for x in decisions if x.get("ceiling")]
    peak = []
    for q in items:
        m,s,p,a,j = q["key"]
        if q["fraction"]>=F(1,10):
            digits = [format(q[k],".6f").lstrip("0") for k in ("mu","gain","ceiling","fraction")]
            peak.append([lab((m,str(s))),str(p),a,j,*digits])
    assert len(peak)==int(study[-1][5])
    print("Matching",len(items),sum(z["ceiling"]>=F(1,100) for z in items),
          "medians",float(median(z["mu"]for z in items)),float(median(z["ceiling"]for z in items)))
    return {"maxmarks":counts,"floorfits":study,"largest":peak}


def normalized(table):
    def cell(x):
        x = str(x).replace("−","-").replace(",","")
        # Spaced slashes in account / role labels are not fractions.
        # Keep even "0 / 0" and "1 / 0" as labels during the comparison.
        if " / " in x:
            return x
        try:
            return F(x)
        except ValueError:
            return x
    return [[cell(x) for x in row] for row in table]


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path,help="manuscript figures.json file to compare")
    p.add_argument("--show",action="store_true",help="display machine-readable exhibit rows after summary")
    opts = p.parse_args()
    tables = {**examples(),**trained(),**followups(),**inverse(),**restriction(),**positive_margin(),
              **continuous(),**all_changed()}
    points = timing()
    assert sum(int(r[1]) for r in tables["sourcecost"]) == 144
    assert sum(int(r[2]) for r in tables["sourcecost"]) == 1691
    assert sum(int(r[3]) for r in tables["sourcecost"]) == len(points)
    print("Reconstructed",len(tables),"tables and",len(points),"positive differences")
    if opts.check:
        graph = json.loads(opts.check.read_bytes())
        assert {k for k,v in graph.items() if "heads" in v} == set(tables)
        for k,v in tables.items():
            a,b = normalized(v),normalized(graph[k]["data"])
            assert a == b,(k,[(x,y) for x,y in zip(a,b) if x!=y][:1])
        other = sorted(graph["positive"]["observations"])
        assert len(points) == len(other)
        for x,y in zip(points,other):
            assert x[:5] == y[:5] and abs(x[5]-y[5]) < 1.e-14,(x,y)
        print("All cells and plotted observations agree")
    if opts.show:
        print(json.dumps(dict(tables=tables,positive=points),sort_keys=True))


if __name__ == "__main__":
    main()
