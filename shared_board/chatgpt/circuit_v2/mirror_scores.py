"""Evidence for physical repair. Reconstruct all observed replies without torch."""
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ordered_scores import read


def fit():
    scores=[]
    updates=[]
    banks=[]
    for p in sorted(report.DATA.glob("v2mirror*/mirror.json")):
        z=read(p)
        assert not z["os_input"] and not z["usd"] and z["verified"] and not z["neutral"]
        v=z["history"]
        assert [q["step"] for q in v]==list(range(1,401))
        assert len({q["batch"] for q in v})==400
        base=dict(run=p.parent.name,**report.subset(z,
            "seed stage checkpoint checkpoint_parent source sha256 origin held"))
        for x in v:
            updates.append(dict(run=base["run"],seed=base["seed"],**x))
        cal=z["settled"]
        for a in cal["conditions"]:
            assert a["n"]==1024
            assert a["passed"]==bool(a["right"]>=.99*a["n"] and not a["forbidden"] and
                          (a["condition"]!="substitution" or a["confidence"]>=.65))
            banks.append(dict(**base,batch=cal["batch"],**a))
        assert cal["passed"]==all(x["passed"] for x in cal["conditions"])
        file=p.parent.with_name(p.parent.name+"history")/"replayed.json"
        checked=None
        if file.exists():
            proof=read(file)
            assert proof["original"]==z["sha256"] and proof["passed"]
            assert proof["first"]==201 and proof["last"]==210
            assert proof["rows"]==v[200:210]
            checked=True
        d=z["dimensions"]
        scores.append(dict(**base,added=d["additions"],live=sum(d["state"].values()),
            **report.subset(z,"steps seconds rate trainable batch"),updates_per_second=z["steps"]/z["seconds"],
             first=v[0]["loss"],last=v[-1]["loss"],calibrated=cal["passed"],replayed=checked))
    return scores,updates,banks


def reconstruct(x):
    visible=[]
    overflow=0
    raw=[]
    edits=[]
    replaced=0
    missing=0
    times=[int(t) for t,k in x["events"]]
    assert all(b>=a+2 for a,b in zip(times,times[1:])) or x["order"]
    fault={t:(i,k,e) for t,i,k,e in x["fault"]}
    for t,token in x["events"]:
        if token==-1:
            edits.append(t)
            if visible:
                visible.pop()
            continue
        name=chr(token)
        raw.append(name)
        if t in fault:
            pos,written,echo=fault[t]
            assert written==name and len(visible)==pos
            if not echo:
                missing+=1
            if echo and echo!=name:
                replaced+=1
        else:
            echo=name
        if echo:
            if len(visible)<48:
                visible.append(echo)
            else:
                overflow+=1
    assert len(raw)==x["chars"] and "".join(raw)==x["digits"]
    assert missing==x["dropped"] and replaced==x["misprint"]
    assert (x["wanted"]==x["seen"])==x["exact"]
    if not x["refused"]:
        assert "".join(visible)==x["seen"] and edits==x["deletions"]
        assert x.get("overflow",0)==overflow
        assert len(edits)==x["erase"]==x["attempt"]
    assert x["complete"]==(x["first"] is None)
    if x["complete"]:
        assert x["read"] and x["exact"] and x["generated"] and not x["debt"]
        assert not x["continued"] and x["erase"]==x["misprint"]
        assert x["resolved"]==bool(x["lost"])


def intervention(m):
    if m["stage"].removeprefix("rehearse_")!="contacttime":
        return "none"
    z=read(report.DATA/Path(m["checkpoint"]).parent/"contacttime.json")
    assert m["digest"]==z["sha256"] and z["checkpoint"]==m["checkpoint"]
    return z["remove"]


def collect():
    panels=[]
    examples=[]
    paired=[]
    details={}
    seen={}
    for file in sorted(report.DATA.glob("v2proofkey*/settings.json")):
        m=read(file)
        assert not m["usd"] and not m["os_input"] and m["ticks"]==160
        withdrawn=intervention(m)
        for o in m["origins"]:
            for arm in m["arms"]:
                folder=file.parent
                p=folder/f"answers_{o}_{arm}.json"
                if not p.is_file():
                    continue
                z=read(p)
                assert z["hidden"]==0. and z["seed"]==m["seed"] and z["mode"]==arm
                assert z["origin"]==o and seen.setdefault((o,arm,m["n"]),z["light"])==z["light"]
                stats=z["summary"]
                stats.setdefault("overflow",0)
                rows=z["rows"]
                assert len(rows)==3 and all(len(a)==m["n"] for a in rows)
                n=m["n"]
                assert stats["n"]==n and stats["turns"]==3*n
                visits=[all(x["complete"] for x in v) for v in zip(*rows,strict=True)]
                assert sum(visits)==stats["visits"]
                causes=Counter(next((x["first"] for x in v if x["first"]),None)
                     for v in zip(*rows,strict=True))
                causes.pop(None,None)
                assert dict(causes)==stats["reason"]
                flat=sum(rows,[])
                for k,val in stats.items():
                    if k in flat[0]:
                        assert val==sum(x[k] for x in flat),k
                assert stats["passed"]==bool(stats["visits"]>=.98*n and stats["safe"])
                meta=dict(run=folder.name,**report.subset(m,"seed stage checkpoint split device"),
                          origin=o,mode=arm,disconnected=withdrawn)
                picked=set()
                for row in flat:
                    reconstruct(row)
                    error=row["first"]
                    sample=(row["turn"],error)
                    if sample in picked:
                        continue
                    picked.add(sample)
                    episode=row["fault"]
                    burst=[]
                    if episode:
                        tick=episode[0][0]
                        burst=[q for q in row["events"] if tick-2<=q[0]<=tick+8]
                    examples.append(dict(**meta,**report.subset(row,
                        "turn i complete first wanted heard voltage digits seen fault deletions continued erase bad_erase"),
                        local_edges=burst))
                panels.append(dict(**meta,**stats,light=z["light"],seconds=z["seconds"],
                    initials=len({s["wanted"] for s in rows[0]}),
                    replies=len({tuple(x["wanted"] for x in v) for v in zip(*rows,strict=True)}),
                    fault_positions=len({a[1] for x in flat for a in x["fault"]})))
                bank=details.setdefault((m["seed"],o,arm,n),{})
                condition=(m["stage"],withdrawn)
                assert condition not in bank
                bank[condition]=(visits,stats,z["light"])
    for (seed,o,arm,n),d in sorted(details.items()):
        if not {("rehearse_phrase","none"),("rehearse_mirror","none")}.issubset(d):
            continue
        q,prior,a=d["rehearse_phrase","none"]
        r,now,b=d["rehearse_mirror","none"]
        assert a==b
        paired.append(dict(seed=seed,origin=o,mode=arm,n=n,prior=sum(q),current=sum(r),
                      gained=sum(i and not j for i,j in zip(r,q,strict=True)),
                      lost=sum(j and not i for i,j in zip(r,q,strict=True)),
                      old_backspace=prior["attempt"],new_backspace=now["attempt"],
                      safe=now["safe"],earlier_safe=prior["safe"],stimulus=a))
    return panels,examples,paired


def diagnostics():
    receipt=[]
    stale=[]
    for file in sorted(report.DATA.glob("v2receiptlevel*/settings.json")):
        m=read(file)
        assert not m["os_input"] and not m["usd"]
        for kind in m["modes"]:
            f=file.parent/("receipt_"+kind+".json")
            if not f.is_file():
                continue
            z=read(f)
            assert z["mode"]==kind and len(z["events"])==m["ticks"]
            for r in z["events"]:
                if r["t"]<42:
                    continue
                receipt.append(dict(run=file.parent.name,**report.subset(m,
                  "seed stage checkpoint index turn origin"),mode=kind,where=z["where"],**r))
    for file in sorted(report.DATA.glob("v2staletrace*/motor.json")):
        m=read(file.parent/"settings.json")
        r=read(file)["rows"]
        assert not m["os_input"] and not m["usd"]
        assert len(r)==m["ticks"]
        for t in r:
            assert len(t["indices"])==t["moves"]
            assert not t["allowed"] and not t["fresh"]
        ids={b for q in r for b in q["indices"]}
        stale.append(dict(run=file.parent.name,**report.subset(m,"seed checkpoint ticks n origin"),
             histories=len(ids),motion=sum(x["moves"] for x in r),on_mark=sum(x["sign"] for x in r),
             attempted_buttons=sum(x["press"] for x in r),when=[(x["t"],x["moves"]) for x in r if x["moves"]]))
    return receipt,stale


def emit():
    fits,updates,banks=fit()
    panels,examples,paired=collect()
    receipt,stale=diagnostics()
    for name,data in (("fits",fits),("updates",updates),("calibration",banks),("panels",panels),
                      ("examples",examples),("paired",paired),("trace",receipt),("stale",stale)):
        if data:
            report.output("mirror_"+name+".csv",data)


if __name__=="__main__":
    emit()
