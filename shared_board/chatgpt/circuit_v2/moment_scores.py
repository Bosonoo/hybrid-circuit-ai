"""Public counts and first-contact measures. No fragment of the story or any piece ID."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import moment as m
import report


def inspect(h,take):
    table=defaultdict(list)
    for i in (1,2,3):
        for a in m.PARENTS:
            p=m.folder(h,a,i)
            for k in m.ARMS:
                meta=dict(actor=a,seed=i,arm=k)
                verified={}
                for panel in m.PANELS:
                    u=k+"_"+panel
                    f=p/(u+".json")
                    if not f.exists():
                        continue
                    r=take(f)
                    cfg=r["settings"]
                    assert m.previous(h,a,i,k,panel,take)[0]==cfg
                    s=r["score"]
                    assert s==m.scores(r["fixed"],r["taps"])
                    receipt=p/(u+"_restart.json")
                    signed=int(receipt.is_file())
                    if signed:
                        assert take(receipt)==dict(settings=m.signature(cfg),source=m.digest(f),
                                             repeated=m.signature([r["fixed"],r["taps"],s]))
                        verified[panel]=s
                    data=dict(**meta,panel=panel,verified=signed)
                    settings={q:v for q,v in cfg.items() if q not in ("level","code")}
                    table["conditions"].append(dict(**settings,
                          scale_flat=cfg["level"][0],scale_sharp=cfg["level"][-1],
                          **{"code_"+x:v for x,v in cfg["code"].items()},
                          file=m.digest(f),proof=m.digest(receipt) if signed else "pending"))
                    table["results"].append(dict(**data,**s))
                    for name in ("fixed","taps"):
                        for q in r[name]:
                            table[name].append(dict(**data,**q))
                joined=m.combined(verified)
                if joined:
                    table["seeds"].append(dict(**meta,**joined))
    return table


def emit():
    data=inspect(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for name,entries in data.items():
        for j in range(0,len(entries),500):
            report.output("moment_"+name+"_%02d.csv"%(1+j//500),entries[j:j+500])
    print("MOMENT",*[len(data[k]) for k in ("conditions","results","fixed","taps","seeds")])


if __name__=="__main__":
    emit()
