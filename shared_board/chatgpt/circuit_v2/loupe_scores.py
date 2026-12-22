"""LOUPE. Recover each contact class and paired reaction from fixed controls."""
from pathlib import Path
import sys
import numpy as np
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import loupe as m
from duplex_scores import compact
from loupe import digest,signature,u,c


def audit(t,h,a,i,k,get):
    p=m.folder(h,a,i,k)
    if not (p/"settings.json").exists():
        return
    src=u.folder(h,a,i,k)
    config=get(p/"settings.json")
    assert config==m.spec(src)
    ready=int((p/"restart.json").is_file())
    tag=dict(actor=a,seed=i,reader=k,replay=ready)
    t["source"].append(dict(**tag,method=signature(config),receipt=config["fit"]))
    if not (p/"result.json").is_file():
        return
    result=get(p/"result.json")
    assert signature(config)==result["settings"]
    if ready:
        assert get(p/"restart.json")==dict(result=digest(p/"result.json"),verified=1)
    for panel in c.PANELS:
        home=src/(panel+"_pairs.json")
        task=p/(panel+".json")
        files=get(task)
        assert result["panels"][panel]==digest(task) and files["input"]==digest(home)
        earlier=get(home)["records"]
        labels=[c.labels(r) for r in c.build(panel)]
        for arm,rec in files["records"].items():
            assert rec["ordinary"]==earlier[arm]["exact"] and rec["side"]==earlier[arm]["side"]
            assert rec["correct_slot"]==labels
            q=dict(**tag,panel=panel,arm=arm)
            z=m.total(rec)
            assert z==result["summary"][arm][panel]
            assert rec["hard"]==rec["top"]
            assert all(sum(x)==6 for x in rec["examiner"])
            t["summary"].append(dict(**q,**z["summary"]))
            for step,b in z["changes"].items():
                t["controls"].append(dict(**q,control=step,**b))
            vals={h:np.asarray(v).reshape(64,12) for h,v in rec.items()}
            for j in range(64):
                bits={name:compact(x[j]) for name,x in vals.items()
                           if name not in ("correct_slot","slot","mass","rank")}
                seq={name:" ".join(map(str,vals[name][j])) for name in
                             ("correct_slot","slot","mass","rank")}
                t["pairs"].append(dict(**q,j=j,**bits,**seq))
    for arm,records in result["summary"].items():
        choice=m.recommend(records)
        assert choice==result["enough"][arm]
        t["threshold"].append(dict(**tag,arm=arm,**choice))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in u.r.c.GROUPS:
            for k in u.r.c.READERS if a=="barebriefbase" else ("local",):
                audit(t,report.DATA,a,i,k,lambda x:report.read(x.relative_to(report.DATA)))
    for field,rows in t.items():
        for j in range(0,len(rows),2050):
            name="loupe_"+field+"_%02d.csv"%(j//2050+1)
            report.output(name,rows[j:j+2050])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("LOUPE",len(t["source"]),len(t["summary"]),len(t["pairs"]))


if __name__=="__main__":
    emit()
