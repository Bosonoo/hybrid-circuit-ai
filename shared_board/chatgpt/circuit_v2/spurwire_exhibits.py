"""Rebuild the earlier MARKWIRE exhibits and the two later endpoint appendices.

The data for the ordinal codes come from the frozen files, never from a PDF.
"""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markwire_exhibits as old
from markwire_exhibits import line, read, total
import spurwire as sw
import sevenwire as sv


def status(k, m):
    v = old.verdict(k,m)
    if v != "Open":
        return v
    if k == m+1:
        return "Yes"
    if old.root(k,m) == 6:
        cap, parts = sv.optimal(m)
        z = 2**(k-2*m)
        if cap > z or (cap == z and parts[0] >= 3):
            return "Yes"
    return v


def spur(tabs, figs):
    def words(ws):
        return "".join("S" if w==4 else str(w) for w in ws)
    early = set(uv[0] for uv in sw.catalogue())
    tabs["threesites"] = []
    for ab in sorted(early):
        types, h = sw.first_two(ab)
        tabs["threesites"].append(line(*ab, words(types), words([h]), sw.regime(ab)))
    def disp(row):
        return "".join(map(str,row))
    tabs["frozen"] = [line(name, *(disp(v)for v in values))
                      for name,values in (("Tag",sw.TAG), ("Last",sw.END))]
    tabs["signmove"] = [line(i,*s.replace("-","−")) for i,s in enumerate(sw.SIGNS)]
    ranges = [[("S", "0, 1, 2, 3, 4, 5, 6, 7"), ("4, 5, 6, 7","0, 1, 2, 3")]]
    for mode in (1,2):
        groups = {}
        for ab in early:
            if sw.regime(ab) != mode:
                continue
            for p in sw.pairs(sw.first_two(ab)[0]):
                _, ((vs,h),) = sw.after_two(ab,p)
                groups.setdefault(h,set()).update({0,*vs} - {h})
        ranges.append([(i,", ".join(map(str,sorted(groups[i])))) for i in sorted(groups)])
    tabs["opposed"] = [line(i,h,neg) for i,rows in enumerate(ranges) for h,neg in rows]
    centers = []
    for mode in range(3):
        ab = min(a for a in early if sw.regime(a) == mode)
        chart = sw.terminal(ab,F(1,6))
        centers.append([line(row[0][0],row[1][0]) for row in chart])
    figs["tagnine"] = centers
    numbers = set()
    for mult in product(range(3), repeat=7):
        row = [w for w, n in enumerate(mult,1) for _ in range(n)]
        hist = tuple(sum((u>>i)&1 for u in row) for i in range(3))
        if sorted(hist) != [1,2,2]:
            continue
        q = set(combinations([0,0]+row,2))
        svectors = {tuple(x+y for x,y in zip(sw.TAG[u],sw.TAG[v])) for u,v in q}
        assert len(q)==len(svectors)
        numbers.add((hist,tuple(row),len(q)))
    assert len(numbers)==27
    tabs["typesums"] = []
    for h in sorted({w[0]for w in numbers}):
        z = sorted((disp(v),n)for k,v,n in numbers if k==h)
        tabs["typesums"].append(line(disp(h), ", ".join(v for v,_ in z), sum(n for _,n in z)))


def seven(tabs,figs):
    blocks = read("seven_blocks")
    tabs["blocksizes"]=[]
    for m in range(1,6):
        b = [r for r in blocks if r["size"]==m]
        last = b[-1]
        tabs["blocksizes"].append(line(m, sv.RATES[m], last["sources"], f'{last["pairs"]:,}',
                                        f'{total(b,"pairs"):,}',f'{total(b,"checks"):,}'))
    armed = {}
    for r in read("seven_guards"):
        s = r["total"]
        armed.setdefault(s,set()).update(sv.LETTERS[r[k]]for k in ("a","b"))
    tabs["tagsets"] = [line(s,", ".join(map(str,sorted(armed[s]))),sv.unused(s))
                       for s in sorted(armed)]
    demo = []
    for i in (1,2,3,4,5,7,8,10,15,30,31):
        cap, parts = sv.optimal(i)
        maximum = (7**i).bit_length()-1
        if 6**i > 2**maximum:
            continue
        demo.append(line(i,maximum," + ".join(map(str,parts)),f"{cap:,}",
                         f"{2**(maximum-2*i):,}", status(maximum,i)))
    tabs["limitrange"]=demo
    figs["sevencap"] = [line(row["m"],row["k"],row["capacity"],row["needed"],row["covered"])
                          for row in read("seven_range") if row["m"]<=40]
    q = F(1,14)
    figs["sevenhole"]=[[line(d,sv.adjusted(d,h,q)) for d in range(7)if d!=h]for h in (4,5,6)]
    code=sv.Book(14,5)
    tabs["sevenexample"]=[]
    for j in range(6):
        u,v=[tuple(code.forward(i,(1<<j)-1,j))for i in (512,0)]
        def fmt(w):
            return "".join(map(str,w)),sum(d*7**i for i,d in enumerate(w))
        if j<5:
            a=u[j]+v[j]
            tags=[a,sv.unused(a)]
        else:
            tags=["—","—"]
        tabs["sevenexample"].append(line(j,*fmt(u),*fmt(v),*tags))


def tests(tabs):
    data=read("spur_scores")
    tabs["spurexams"]=[]
    for m in sorted(set(row["m"] for row in data)):
        p=[r for r in data if r["m"]==m]
        tabs["spurexams"].append(line(m,p[0]["mode"].title(),f'{p[0]["runs"]:,}',
            *(f"{total(p,k):,}" for k in ("runs","beyond","scores","tight"))))
    data=read("seven_scores")
    tabs["sevenexams"]=[]
    for k in sorted(set(row["k"] for row in data)):
        p=[r for r in data if r["k"]==k]
        tabs["sevenexams"].append(line(k,p[0]["m"],
            *(f"{total(p,h):,}" for h in ("runs","exclusions","repeated","partners","scores","tight"))))


def assemble():
    data, series = old.assemble()
    for row in data["bounds"]:
        row[5] = status(int(row[0]),int(row[1]))
    series["gridregion"] = [[status(k,m)for m in range(1,15)]for k in range(29)]
    spur(data,series)
    seven(data,series)
    tests(data)
    return data,series


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    data,series=assemble()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        needed={name:f["data"] for name,f in figs.items() if "heads" in f}
        assert data.keys()==needed.keys()
        for key,t in needed.items():
            assert data[key]==t,key
        for k,v in series.items():
            assert v==figs[k]["series"],k
        print(len(data),"tables",len(series),"numeric figures match")
    else:
        print(json.dumps([data,series]))
