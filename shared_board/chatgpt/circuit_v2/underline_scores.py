"""UNDERLINE. Audit the supervised treatments and join actual-draft comparisons by arm."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from deskbrief_scores import compact
from duplex_scores import compact as pair_bits
import underline_run as u
from underline_run import c,r,digest,signature,db


def pairs(t,header,records,tables,panel):
    for arm,batch in records.items():
        assert u.totals(batch)==tables[arm]
        for j in range(c.c.TEST):
            bits={}
            for k,w in batch.items():
                both=w[j*2]+w[j*2+1]
                assert len(both)==12 and all(x in (0,1) for x in both)
                bits[k]=pair_bits(both)
            t["pairs"].append(dict(**header,panel=panel,arm=arm,j=j,**bits))
        t["panels"].append(dict(**header,panel=panel,arm=arm,**tables[arm]))


def inspect(t,h,a,i,k,get):
    p=u.folder(h,a,i,k)
    if not (p/"settings.json").exists():
        return
    doc=get(p/"settings.json")
    base=r.folder(h,a,i,k)
    ref=u.revised.folder(h,a,i,k)
    cfg=get(base/"settings.json")
    assert cfg==r.config(a,i,k,cfg["inputs"])
    assert get(ref/"restart.json")["result"]==digest(ref/"result.json")
    assert doc==u.config(cfg,db.restart(ref))
    name=dict(actor=a,seed=i,reader=k)
    t["setup"].append(dict(**name,receipt=signature(doc),parent=doc["parent"],start=doc["initial"],
        words=doc["words"],steps=doc["steps"],batch=doc["batch"],weights=doc["weights"],
        contacts=doc["contacts"],salt=c.SALT,rate=doc["rate"],clip=doc["clip"],deck=doc["forms"],
        schedule=doc["schedule"],script=signature(doc["additional"]),permutation=doc["permutation"],
        same=doc["unchanged"],total=doc["targets"],auxiliary=doc["coeff"]))
    for arm in c.ARMS:
        f=p/(arm+".json")
        if not f.exists():
            continue
        info=get(f)
        assert info["mode"]==arm and info["settings"]==signature(doc)
        assert info["file"]==digest(p/(arm+".pt")) and info["flat"]!=doc["initial"]
        assert [x["step"] for x in info["samples"]]==[1,2,*range(64,769,64)]
        for z in info["samples"]:
            t["fit"].append(dict(**name,arm=arm,seconds=info["seconds"],file=info["file"],
                                    flat=info["flat"],**z))
    if not (p/"study.json").is_file():
        return
    x=get(p/"study.json")
    assert x["config"]==signature(doc) and x["gate"]==u.decision(x["panels"])
    assert x["fits"]=={arm:digest(p/(arm+".json")) for arm in c.ARMS}
    again=int((p/"restart.json").exists())
    if again:
        assert get(p/"restart.json")==dict(verified=1,result=digest(p/"study.json"))
    header=dict(**name,checked=again,gate=x["gate"])
    for panel in c.PANELS:
        q=p/(panel+"_pairs.json")
        raw=get(q)
        assert raw["panel"]==panel and digest(q)==x["pairs"][panel]
        pairs(t,header,raw["records"],x["panels"][panel],panel)
    for part in db.DIAGNOSTICS:
        if not (p/(part+".json")).is_file():
            continue
        root=db.folder(h,a,i,k,part)
        old=get(root/"result.json")
        y=get(p/(part+".json"))
        assert y["source"]==db.restart(root)==digest(root/"restart.json")
        assert y["parent"]==digest(p/"study.json")
        for mode in u.VISITS:
            assert y["views"]["frozen"][mode]==old["summary"][mode]
        decision=u.decide(x["gate"],y["views"],old["summary"]) if part=="paper" else -1
        assert y["passed"]==decision
        check=int((p/(part+"_restart.json")).is_file())
        if check:
            assert get(p/(part+"_restart.json"))==dict(checked=1,record=digest(p/(part+".json")))
        for arm,views in y["views"].items():
            for mode,z in views.items():
                row=z["rows"]
                assert z["counts"]=={m:sum(v) for m,v in row.items()}
                n=48 if part=="paper" else 4
                assert all(len(v)==n for v in row.values())
                assert row["all3"]==[int(all(row[m+"_hit"][j] for m in db.ROLES)) for j in range(n)]
                tag=dict(**name,part=part,n=n,arm=arm,mode=mode,checked=check,combined=decision)
                t["transfers"].append(dict(**tag,**z["counts"]))
                t["bits"].append(dict(**tag,fingerprint=z["proof"],**{m:compact(v) for m,v in row.items()}))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in r.c.GROUPS:
            for k in r.c.READERS if a=="barebriefbase" else ("local",):
                inspect(t,report.DATA,a,i,k,lambda q:report.read(q.relative_to(report.DATA)))
    for field,rows in t.items():
        for j in range(0,len(rows),6000):
            name="underline_"+field+"_%02d.csv"%(j//6000+1)
            report.output(name,rows[j:j+6000])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("UNDERLINE",len(t["setup"]),len(t["panels"]),len(t["transfers"]))


if __name__=="__main__":
    emit()
