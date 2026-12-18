"""Parity diagnostics and optically matched comparisons. No model loading."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ordered_scores import read
import report


def parity():
    rows=[]
    for p in sorted(report.DATA.glob("v2sizesprobe*/probe.json")):
        s=read(p)
        for v in s["measures"]:
            if v["mode"]!="single":
                continue
            j=s["measures"].index(v)
            z=read(p.parent/f"receptor_{j}.json")
            assert v["fingerprint"]==z["fingerprint"]
            for x in (0,1):
                for y in (0,1):
                    a=[r for r in z["rows"] if r["true"][0]%2==x and r["true"][1]%2==y]
                    misses=Counter((int(r["selected"][0]-r["true"][0]),int(r["selected"][1]-r["true"][1]))
                          for r in a if not r["correct"])
                    rows.append(dict(run=p.parent.name,seed=s["seed"],k=v["side"]//8,method=v["method"],
                       x_odd=x,y_odd=y,n=len(a),correct=sum(r["correct"] for r in a),
                       errors=" | ".join(f"({k},{l})={count}" for (k,l),count in misses.most_common(4))))
    return rows


def verify(z):
    rows=z["rows"]
    assert len(rows)==z["n"]==64
    for j in range(0,64,4):
        start=rows[j]
        for q,row in enumerate(rows[j:j+4]):
            assert row["quartet"]==j//4
            assert row["x"]==start["x"]+q%2 and row["y"]==start["y"]+q//2
            for arm in ("old","near"):
                a=row[arm]
                ok=(not a["found"]) if z["duplicate"] else (
                   a["found"] and not a["dx"] and not a["dy"] and a["k"]==z["k"])
                assert a["correct"]==ok
    for arm in ("old","near"):
        assert sum(t[arm]["correct"] for t in rows)==z[arm]==z[arm+"_odd"]+z[arm+"_even"]
        assert all(z[arm+"_"+parity]==sum(t[arm]["correct"] and t["y"]%2==n for t in rows)
                   for n,parity in enumerate(("even","odd")))
        assert sum(all(x[arm]["correct"] for x in rows[j:j+4]) for j in range(0,64,4))==z[arm+"_quartets"]
    assert z["matched"]==sum(t["native"]>=.96 for t in rows)
    assert z["gained"]==sum(t["near"]["correct"] and not t["old"]["correct"] for t in rows)
    assert z["lost"]==sum(t["old"]["correct"] and not t["near"]["correct"] for t in rows)


def judge(r):
    shift=r["k"]==20 and not r["duplicate"] and r["method"]!="bicubic"
    gap=(r["old_even"]-r["old_odd"])/32.
    new_gap=(r["near_even"]-r["near_odd"])/32.
    threshold=64 if r["duplicate"] else .98*64
    return dict(before_gap=gap,after_gap=new_gap,phase_cost=(gap>=.10) if shift else None,
            native_ok=r["matched"]>=.98*64,
            recovered=(new_gap<=gap*.5) if shift else None,
            qualified=bool(r["near"]>=threshold and r["lost"]==0))


def emit():
    panels=[]
    examples=[]
    for p in sorted(report.DATA.glob("v2alignment*/phase_study.json")):
        info=read(p.parent/"settings.json")
        assert not info["os_input"] and not info["usd"] and not info["updates"]
        s=read(p)
        assert len(s["measures"])==8
        for j,m in enumerate(s["measures"]):
            assert info["groups"][j]==[m["k"],m["method"],m["duplicate"]]
            z=read(p.parent/f"alignment_{j}.json")
            assert z["seed"]==info["seed"]==s["seed"]
            assert all(z[k]==v for k,v in m.items())
            verify(z)
            panels.append(dict(run=p.parent.name,**m,**judge(m)))
            seen=set()
            for row in z["rows"]:
                a=row["old"]
                b=row["near"]
                key=(a["correct"],b["correct"])
                if key in seen:
                    continue
                seen.add(key)
                examples.append(dict(run=p.parent.name,origin=m["origin"],k=m["k"],method=m["method"],
                       duplicate=m["duplicate"],**report.subset(row,"quartet x y native"),
                       **{"old_"+k:v for k,v in a.items()},**{"near_"+k:v for k,v in b.items()}))
    for label,data in (("grid",parity()),("study",panels),("examples",examples)):
        if data:
            report.output("phase_"+label+".csv",data)


if __name__=="__main__":
    emit()
