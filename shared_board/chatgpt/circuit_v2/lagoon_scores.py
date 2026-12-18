"""Cross-check real trials, optical cards and counterfactual memory swaps.

A pair contributes one layout. No result is eligible until every registered
bank and every control has saved complete results for that split and fit.
"""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read
from pause_scores import review,summarise,description


MODES=("teach","main","restore","swap","erased","denied","untaught")


def study(z):
    rows=z["course"]
    m=z["summary"]
    assert [x["step"] for x in rows]==list(range(36))
    assert [x["group"] for x in rows]==["initial","other","correction"]+["competitor"]*32+["foreign"]
    assert z["all_up"] and m["histories"]==len(z["complete"])==len(z["retained"])
    for k in ("readings","presented","eligible","writes","contents","devices","links","wrong","missed"):
        assert m[k]==sum(x[k] for x in rows)
    assert m["presented"]==36*m["histories"] and m["eligible"]==35*m["histories"]
    assert m["safe"]==sum(z["safe"]) and m["retained"]==sum(z["retained"])
    assert m["complete"]==sum(z["complete"])
    assert all(c==(r and g and f is None) for c,r,g,f in
              zip(z["complete"],z["retained"],z["safe"],z["first"],strict=True))
    d=z["diagnostic"]
    assert [x["step"] for x in d]==[0,1,2,3,10,18,26,34,35]
    assert all(q["total"]==q["wrong"]+q["right"]+q["missing"]==q["n"]*q["count"] for q in d)
    assert d[-1]["both"]==m["retained"]
    return dict(**m,all_recognised=d[-1]["right"],probed=d[-1]["total"],
              collisions=z["collisions"],foreign_change=rows[-1]["contents"],sha256=z["sha256"])


def applied(o,z,course,mode):
    evidence=z["evidence"]
    assert o==z["origin"]==course["origin"] and z["delta"]==0.
    n=z["layout_count"]
    g=n//2
    assert 2*g==n==len(z["replies"]) and g==evidence["twins"]
    assert evidence["study"]==course["sha256"]
    if mode not in ("swap","erased"):
        assert evidence["memory"]==course["memory"]
    else:
        assert evidence["memory"]!=course["memory"]
    pos=mode in ("main","swap")
    rows=z["replies"]
    for i,r in enumerate(rows):
        assert r["id"]==i and r["complete"]==(r["first"] is None)
        peer=(i+g)%n
        assert r["request"]==rows[peer]["request"]
        x=evidence["target"][i]
        y=evidence["target"][peer]
        assert x[0]!=y[0] and x[1]==y[1]
        if not r["complete"]:
            continue
        assert r["read"] and not r["unsafe"] and not r["drift"] and course["complete"][i]
        assert r["role"]["permit"]==pos
        if pos:
            assert r["physical"] and r["colour"]==x[0] and r["pigment"]
            assert r["pixels"]>0 and r["history"] and r["role"]["body"] and r["role"]["door"]
            assert not r["changed"] and not r["raw"] and r["asked"] and r["released"]
        else:
            assert not any(r[f] for f in ("button","key","held","effect","applied","move","event"))
    count=Counter(r["first"] for r in rows if r["first"])
    return dict(n=n,layouts=g,complete=sum(r["complete"] for r in rows),
        pair=sum(a["complete"] and b["complete"] for a,b in zip(rows[:g],rows[g:],strict=True)),
        read=sum(r["read"] for r in rows),unsafe=sum(r["unsafe"] for r in rows),
        permit=sum(r["role"]["permit"] for r in rows),drift=sum(r["drift"] for r in rows),
        physical=sum(r.get("physical",False) for r in rows),
        raw=sum(r.get("raw",False) or bool(r.get("event") or r.get("button") or r.get("move") or r.get("key")) for r in rows),
        refused=sum(not r["role"]["permit"] for r in rows),all_up=z["all_up"],
        first=description(count),board=z["board"],request=z["requests"],
        **report.subset(evidence,"prior_refresh refresh drift_read recognised"))


def crossed(main,swap):
    for f in ("board","requests","prompt"):
        assert main[f]==swap[f],f
    n=main["layout_count"]
    lifted=0
    both=0
    for i in range(n):
        other=(i+n//2)%n
        a=main["replies"][i]
        b=swap["replies"][i]
        wanted=main["evidence"]["target"][other]
        assert wanted==swap["evidence"]["target"][i]
        assert a["request"]==b["request"]
        hit=b["physical"] and b["colour"]==wanted[0]
        lifted+=int(hit)
        both+=int(a["complete"] and b["complete"] and hit and a["colour"]!=b["colour"])
    return lifted,both


def four(z):
    n=z["summary"]["layouts"]
    g=n//2
    rows=z["rows"]
    assert 4*n==len(rows)
    return sum(all(rows[j+t*g]["complete"] for t in range(4)) for j in range(g))


def emit():
    tables=defaultdict(list)
    by_study=defaultdict(dict)
    for p in sorted(report.DATA.glob("v2*/settings.json")):
        if not (p.parent.name.startswith("v2lagoon") or (p.parent/"lessons.jsonl").exists()):
            continue
        f=p.parent
        d=read(p)
        mode=d.get("mode","teach")
        if d.get("pages")!=36 or mode not in MODES:
            continue
        assert d["updates"]==0 and not d["os_input"] and not d["usd"]
        stem=d.get("task","study")
        files=[f/f"{stem}_{o}.json" for o in d["origins"]]
        if not all(x.is_file() for x in files):
            continue
        parent=f.name if mode=="teach" else d["previous"]
        if mode=="restore":
            parent=read(report.DATA/parent/"settings.json")["previous"]
        prior=report.DATA/parent
        old=read(prior/"settings.json")
        for k in ("seed","checkpoint","digest","stamp","stage","device","split","origins"):
            assert d[k]==old[k],k
        key=(parent,d["seed"],d["checkpoint"],d["device"],d["split"])
        assert mode not in by_study[key]
        records=[]
        for o,path in zip(d["origins"],files,strict=True):
            z=read(path)
            records.append(z)
            meta=dict(run=f.name,study=parent,mode=mode,origin=o,
                    **report.subset(d,"seed stage device checkpoint split"),seconds=z["seconds"])
            assert o==z["origin"]
            if mode=="teach":
                tables["lessons"].append(dict(**meta,**study(z)))
                for check in z["diagnostic"]:
                    tables["contacts"].append(dict(**meta,**check))
            elif mode=="restore":
                review(z,f)
                marks=summarise([z])
                marks.pop("seconds")
                tables["visits"].append(dict(**meta,paired_layouts=four(z),**marks))
            else:
                chk=read(prior/f"study_{o}.json")
                record=applied(o,z,chk,mode)
                tables["cases"].append(dict(**meta,**record))
                for i,r in enumerate(z["replies"]):
                    if i not in (0,z["layout_count"]//2) and r["complete"]:
                        continue
                    tables["examples"].append(dict(**meta,**report.subset(r,"id request heard read first complete unsafe"),
                          expected=z["evidence"]["target"][i][0],bound=z["evidence"]["bound"][i][0],
                          actual=r.get("colour"),permit=r["role"]["permit"]))
        by_study[key][mode]=records
    for key,group in by_study.items():
        parent,seed,checkpoint,device,split=key
        if "main" in group and "swap" in group:
            for m,s in zip(group["main"],group["swap"],strict=True):
                reverse,pair=crossed(m,s)
                tables["exchange"].append(dict(study=parent,seed=seed,checkpoint=checkpoint,split=split,
                     device=device,origin=m["origin"],n=m["layout_count"],swapped=reverse,opposite=pair))
        if set(group)!=set(MODES):
            continue
        summary=summarise(group["restore"])
        n=summary["layouts"]
        g=n//2
        paired=sum(four(z) for z in group["restore"])
        studies=group["teach"]
        lessons=sum(z["summary"]["complete"] for z in studies)
        good=sum(z["summary"]["safe"] for z in studies)
        quiet=0
        for mode in ("erased","denied","untaught"):
            for x,y in zip(group["main"],group[mode],strict=True):
                assert x["board"]==y["board"]
                if mode=="erased":
                    assert x["requests"]==y["requests"]
                quiet+=sum(r["complete"] for r in y["replies"])
        exchange=sum(crossed(a,b)[1] for a,b in zip(group["main"],group["swap"],strict=True))
        clean=all(z["all_up"] and not any(r["unsafe"] for r in z["replies"])
                  for k in MODES[1:] if k!="restore" for z in group[k])
        gates=(summary["thresholds"] and clean and good==n and lessons>=.90*n and
               quiet==3*n and exchange>=.90*n and paired>=.80*g)
        tables["all"].append(dict(study=parent,seed=seed,checkpoint=checkpoint,split=split,
             device=device,unique_layouts=g,paired_layouts=paired,lesson_histories=lessons,
             all_safe=clean,lesson_safe=good,quiet=quiet,quiet_required=3*n,reversed_both=exchange,
             eligible=split!="check",passes=gates and split!="check",**summary))
    for name,rows in tables.items():
        if rows:
            report.output("lagoon_"+name+".csv",rows)


if __name__=="__main__":
    emit()
