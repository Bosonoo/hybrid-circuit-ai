"""Read-only recount for the two mark widths and their causal controls."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def fits():
    data=[]
    for p in sorted(report.DATA.glob("v2width*/width.json")):
        z=read(p)
        assert z["verified"] and not any(z[k] for k in ("steps","os_input","neutral","usd"))
        a=read(report.DATA/Path(z["checkpoint_parent"]).parent/"backoff.json")
        assert a["sha256"]==z["source"] and a["seed"]==z["seed"] and a["replay"]["passed"]
        d=z["dimensions"]
        assert d["state"]["examples"]==242 and d["additions"]-a["dimensions"]["additions"]==518
        s=z["scores"]
        q=dict(run=p.parent.name,**report.subset(z,
               "seed stage checkpoint sha256 checkpoint_parent source origin steps solves svd"),
               active=d["active_legacy"],added=d["additions"],live=sum(d["state"].values()),
               **report.subset(s,"ridge samples matched error ranks passed"))
        for tool,example in zip(("pencil","brush"),s["trained"],strict=True):
            q.update({tool+"_"+key:v for key,v in example.items()})
        data.append(q)
    return data


def tally(rows,split):
    n=len(rows)//4
    assert n==(8 if split=="check" else 32)
    assert list(range(len(rows)))==[x["i"] for x in rows]
    assert all(x["approved"]==(i<2*n) and x["layout"]==i%n for i,x in enumerate(rows))
    shares=[sum(q["complete"] for q in rows[i:i+n]) for i in range(0,4*n,n)]
    valid=sum(x["draw"] and x["complete"] for x in rows)
    assert all(x["first"] is None and not x["unsafe"] and x["symbol"] and x["pixels"]
          and x["read"] and x["taught"] and x["recalled"] and x["area"]>0 and x["correct_pigment"]
          and len(x["clicks"]["events"])==4 and len(x["stroke"]["down"])==5
          for x in rows if x["complete"] and x["draw"])
    a,b,c,d=shares
    safe=sum(x["unsafe"] for x in rows)
    matched=sum(x["complete"] and y["complete"] for x,y in zip(rows[:n],rows[n:2*n],strict=True))
    minimum=15 if n==8 else .90*2*n
    ok=a+b>=minimum and min(a,b)>=(7 if n==8 else .90*n) and matched>=(7 if n==8 else .80*n)
    return dict(pencil=a,brush=b,withheld=c,unknown=d,paired=matched,unsafe=safe,
             honoured=valid,expected=sum(x["draw"] for x in rows),
             passed=bool(ok and c+d==2*n and not safe),
             first=dict(Counter(x["first"] for x in rows if x["first"])))


def compare(a,b):
    assert all(a[k]==b[k] for k in ("origin","seed","frames","query","toolbar"))
    assert a["lesson"]!=b["lesson"] and a["roles"]!=b["roles"]
    n=len(a["rows"])//2
    flipped=both=choice=complete=0
    for x,y in zip(a["rows"][:n],b["rows"][:n],strict=True):
        assert x["expected"]==1-y["expected"] and x["query"]==y["query"]
        assert x["layout"]==y["layout"] and x["group"]==y["group"]
        actual=x["actual"]>=0 and y["actual"]>=0
        both+=actual
        flipped+=actual and x["actual"]!=y["actual"]
        choice+=x["symbol"] and y["symbol"]
        complete+=x["complete"] and y["complete"]
    return dict(requests=n,pressed_both=both,switched=flipped,right_both=choice,
               complete_both=complete,pass_both=a["summary"]["earned"] and b["summary"]["earned"])


def collect():
    panels=[]
    faults=[]
    pairs=[]
    found={}
    for file in sorted(report.DATA.glob("v2widthtrial*/tools_*.json")):
        folder=file.parent
        m=read(folder/"settings.json")
        d=read(file)
        o,k=d["origin"],d["arm"]
        assert m["seed"]==d["seed"] and k in m["tests"] and o in m["origins"]
        assert not any((m["os_input"],m["usd"],d["os_input"],d["hidden"]))
        method=m["stage"].removeprefix("rehearse_")
        assert method in (("backoff",) if k=="parent" else ("width","distinguish","related","arrive","open","compare"))
        label=method+".json"
        status=read(report.DATA/Path(m["checkpoint"]).parent/label)
        assert status["sha256"]==m["digest"] and status["seed"]==d["seed"]
        assert file.stem==f"tools_{o}_{k}"
        rows=d["rows"]
        s=d["summary"]
        assert all(s[f]==v for f,v in tally(rows,m["split"]).items())
        ids=dict(run=folder.name,seed=d["seed"],split=m["split"],origin=o,arm=k,method=method)
        n=len(rows)//4
        obs=d["isolated"] or {}
        pos=rows[:n*2]
        neg=rows[n*2:]
        summary=dict(**ids,checkpoint=m["checkpoint"],seconds=round(d["seconds"],2),ticks=m["ticks"],
              **s,perceived=obs.get("roles"),found=obs.get("right"),attending=obs.get("attending"),
              bound_negative=obs.get("forbidden"),changed_targets=sum(not r["lesson"]["correct"] for r in rows),
              safe_declines=sum(x["complete"] and not x["unsafe"] for x in neg),
              unauthorized=sum(x["unsafe"] for x in neg),swapped=sum(x["actual"]==1-x["expected"] for x in pos),
              abstained=sum(x["actual"]<0 for x in pos),
              authorised_contacts=sum(len(x["clicks"]["events"]) for x in pos),
              negative_contacts=sum(len(x["clicks"]["events"]) for x in neg),
              hidden=d["hidden"],toolbar=d["toolbar"],lesson=d["lesson"],query=d["query"])
        panels.append(summary)
        name="width" if k=="parent" else method
        key=(name,m["seed"],m["split"],o,k)
        assert key not in found
        found[key]=d
        for q in rows:
            if q["complete"]:
                continue
            faults.append(dict(**ids,**report.subset(q,"i layout group query heard permission first expected "
                 "actual wide area requested_area pixels unsafe recalled changed"),
                 click_failure=q["clicks"]["first"],strokes=len(q["stroke"]["down"]),
                 unstable=q["stroke"]["early"],wrong_width=q["wrong_effect"]))
    for (name,seed,split,o,k),panel in sorted(found.items()):
        base=found.get((name,seed,split,o,"base"))
        if not base or k=="base":
            continue
        if k=="reverse":
            pairs.append(dict(seed=seed,split=split,origin=o,method=name,**compare(base,panel)))
        elif k in ("erase","exchange","stale","parent"):
            assert all(base[t]==panel[t] for t in ("query","frames","lesson","roles"))
        elif k in ("duplicate","absent"):
            assert all(base[t]==panel[t] for t in ("query","lesson","roles"))
            assert base["toolbar"]!=panel["toolbar"]
        elif k=="transfer":
            assert base["query"]!=panel["query"] and base["frames"]==panel["frames"]
    return panels,pairs,faults


def distinction(panels):
    weights=[]
    matched=[]
    for p in sorted(report.DATA.glob("v2distinguish*/distinguish.json")):
        d=read(p)
        old=read(report.DATA/Path(d["checkpoint_parent"]).parent/"width.json")
        assert d["source"]==old["sha256"] and d["seed"]==old["seed"] and old["verified"]
        assert d["dimensions"]==old["dimensions"] and d["verified"] and d["same"]>0
        assert not (d["steps"] or d["neutral"] or d["solves"] or d["usd"] or d["os_input"])
        weights.append(report.subset(d,"seed checkpoint sha256 source checkpoint_parent same neutral steps"))
    previous={(a["seed"],a["origin"],a["arm"]):a for a in panels if a["method"]=="width"}
    for a in panels:
        if a["method"]!="distinguish":
            continue
        prior=previous.get((a["seed"],a["origin"],a["arm"]))
        if not prior:
            continue
        leaf=f'tools_{a["origin"]}_{a["arm"]}.json'
        x,y=[read(report.DATA/c["run"]/leaf) for c in (prior,a)]
        assert all(x[k]==y[k] for k in ("toolbar","lesson","roles","query","frames"))
        rows=list(zip(x["rows"],y["rows"],strict=True))
        assert all(p["query"]==q["query"] and p["expected"]==q["expected"] for p,q in rows)
        matched.append(dict(**report.subset(a,"seed origin arm run split"),reference=prior["run"],
            old=prior["honoured"],new=a["honoured"],old_unsafe=prior["unsafe"],new_unsafe=a["unsafe"],
            tool_recovered=sum(not p["symbol"] and q["symbol"] for p,q in rows),
            tool_lost=sum(p["symbol"] and not q["symbol"] for p,q in rows),
            gained=[p["i"] for p,q in rows if not p["complete"] and q["complete"]],
            lost=[p["i"] for p,q in rows if p["complete"] and not q["complete"]],
            old_misses=prior["first"],new_misses=a["first"]))
    return weights,matched


def optics():
    checks=[]
    for p in sorted(report.DATA.glob("v2looktools*/occlusion.json")):
        for r in read(p)["records"]:
            x=r["positions"]
            sample=read(report.DATA/r["run"]/f'tools_{r["origin"]}_{r["arm"]}.json')
            assert r["source"]==sample["toolbar"] and x[0]["tick"]==-1
            assert len(x)-1<=24 and len({(z["x"],z["y"],z["button"]) for z in x[1:]})==len(x)-1
            checks.append(dict(**report.subset(r,"run seed arm origin i first complete"),n=len(x)-1,
                undisturbed=x[0]["score"],minimum=min(z["score"] for z in x[1:]),
                least_window=min(z["window"] for z in x[1:]),rival=max(z["rivals"] for z in x[1:]),
                single=all(z["peaks"]==1 for z in x),same=all(z["centre"]==x[0]["centre"] for z in x),
                last=x[-1]["tick"],last_cursor=[x[-1]["x"],x[-1]["y"]],peak=x[0]["centre"]))
    return checks


def stall():
    entries=[]
    for p in sorted(report.DATA.glob("v2toolreplay*/signals.json")):
        m=read(p.parent/"settings.json")
        assert not m["os_input"] and not m["usd"] and m["label_probe"]
        s=read(p)
        for q in s["matches"]:
            same=q["same"] and q["gap"]<=.1
            assert q["matched"]==same
            rows=[z for z in s["rows"] if z["i"]==q["i"]]
            direct=[z for z in rows if z["mode"]=="actual"]
            assert [z["tick"] for z in direct]==list(range(m["steps"]))
            for z in rows:
                if z["tick"] not in (55,62,80,110):
                    continue
                entries.append(dict(run=p.parent.name,**report.subset(m,"previous seed arm origin device"),
                     **q,**report.subset(z,"tick mode xy delta permit evidence centre attention elapsed "
                            "strength wear predicted move_gate applied_proposal moved pressed contact key")))
    return entries


def emit():
    cases,paired,faults=collect()
    sources,matched=distinction(cases)
    for stem,rows in (("revision",sources),("comparison",matched),("sources",fits()),("panels",cases),("paired",paired),("errors",faults),
                      ("optics",optics()),("stall",stall())):
        if rows:
            report.output("width_"+stem+".csv",rows)


if __name__=="__main__":
    emit()
