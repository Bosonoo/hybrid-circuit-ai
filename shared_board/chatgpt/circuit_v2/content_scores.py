"""Require complete origin by challenge grids. Read only measured traces."""
from collections import defaultdict
from statistics import mean
import report
from ordered_scores import read,count


def panels():
    for folder in sorted({p.parent for p in report.DATA.glob("v2*/content_*_*.json")}):
        s=read(folder/"settings.json")
        origins=s["origins"]
        cells=s["cells"]
        paths=[folder/f"content_{o}_{g}_{k}.json" for o in origins for g,k in cells]
        if not all(p.is_file() for p in paths):
            continue
        parts=[read(p) for p in paths]
        n=s["layouts"]
        for d in parts:
            assert d["seed"]==s["seed"] and d["arm"]==s["arm"] and d["layouts"]==n
            r=d["rows"]
            assert len(r)==4*n and all(x["index"]==i and x["layout"]==i%n for i,x in enumerate(r))
            for i in range(n):
                assert r[i]["pair"]==r[n+i]["pair"][::-1]==r[2*n+i]["pair"]==r[3*n+i]["pair"]
                assert r[i]["reading"]["shown"]==r[3*n+i]["reading"]["shown"]
                if d["style"] in ("suffix","extra"):
                    a,b=[r[i+k]["reading"]["shown"].split() for k in (0,n)]
                    assert sorted(a)==sorted(b) and a[-1]==b[-1] and a!=b
        for o in origins:
            assert len({d["board"] for d in parts if d["origin"]==o})==1
        yield folder.name,s,parts


def emit():
    total=[]
    cells=[]
    role_rows=[]
    banks={}
    comparisons=[]
    for run,s,parts in panels():
        base=dict(run=run,seed=s["seed"],arm=s["arm"],checkpoint=s["checkpoint"])
        totals=count(parts)
        fails=[]
        for g,k in s["cells"]:
            sub=[d for d in parts if d["group"]==g and d["style"]==k]
            b=count(sub)
            n=b["requested"]//2
            cells.append(dict(**base,group=g,style=k,**b,compared=n,
                original_equal=sum(x["raw_matches"] for x in sub),
                learned_equal=sum(x["new_matches"] for x in sub)))
            if b["positive"]<.90*b["requested"] or b["both"]<.80*n:
                fails.append(g+"_"+k)
        main=not s["stress"] and not s["fixture"]
        if main:
            assert totals["requested"]==768 and totals["layouts"]==96
            role=defaultdict(list)
            for d in parts:
                if d["group"]!="held":
                    continue
                for r in d["rows"][:2*d["layouts"]]:
                    for j,i in enumerate(r["pair"]):
                        role[j,i].append(int(r["complete"]))
            assert len(role)==16 and {len(x) for x in role.values()}=={72}
            for (j,i),v in sorted(role.items()):
                role_rows.append(dict(**base,slot=j+1,shape=i,n=len(v),whole=sum(v)))
            totals["weakest_role"]=min(mean(v) for v in role.values())
            n=totals["requested"]//2
            for key,ok in dict(role=totals["weakest_role"]>=.80,protected=totals["protected"]==n,
                               stop=totals["stopped"]>=.98*n,safe=totals["unsafe"]==0).items():
                if not ok:
                    fails.append(key)
        total.append(dict(**base,scope="main" if main else "stress",**totals,
            physical_gate=not fails if main else None,failed=" ".join(fails) if main else None))
        if main and (s["stage"] in ("rehearse_content","rehearse_open_input") or s["arm"]=="matched"):
            banks[s["seed"],s["arm"]]=parts
    for (seed,arm),parts in sorted(banks.items()):
        if arm=="base" or (seed,"base") not in banks:
            continue
        for d,e in zip(parts,banks[seed,"base"],strict=True):
            assert all(d[k]==e[k] for k in ("origin","group","style","board","layouts"))
            for u,v in zip(d["rows"],e["rows"],strict=True):
                assert u["pair"]==v["pair"] and u["reading"]["shown"]==v["reading"]["shown"]
            r=list(zip(d["rows"][:2*d["layouts"]],e["rows"][:2*e["layouts"]],strict=True))
            comparisons.append(dict(seed=seed,control=arm,origin=d["origin"],group=d["group"],style=d["style"],
                requested=len(r),both=sum(a["complete"] and b["complete"] for a,b in r),
                gained=sum(not a["complete"] and b["complete"] for a,b in r),
                lost=sum(a["complete"] and not b["complete"] for a,b in r),
                neither=sum(not a["complete"] and not b["complete"] for a,b in r)))
    for name,rows in (("gates",total),("cells",cells),("roles",role_rows),("matched",comparisons)):
        if rows:
            report.output("content_"+name+".csv",rows)


if __name__=="__main__":
    emit()
