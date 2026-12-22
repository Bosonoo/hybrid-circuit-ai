"""RECTO. Recompute the registered comparison from the stored role traces."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import recto_run as m


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(records,h,a,i,k):
    q=m.folder(h,a,i,k)
    if not (q/"settings.json").exists():
        return
    cfg=get(q/"settings.json")
    assert m.design(h,a,i,k,get)==cfg
    setting=m.digest(q/"settings.json")
    records["settings"].append(dict(**{s:v for s,v in cfg.items() if s!="code"},
                               **cfg["code"],config=setting))
    tag=dict(actor=a,seed=i,course=k)
    data=[]
    for v in m.t.SPLIT:
        for d in m.DOUBLES:
            dest=q/(v+str(d)+".json")
            if not dest.exists():
                continue
            b=get(dest)
            assert b["panel"]==v and b["draw"]==d
            old=m.source.folder(h,a,i,k)
            p=m.source.item(old,v,d)
            assert b["input"]==m.digest(p)
            assert get(p)["proof"]==m.digest(p.with_suffix(".private"))
            assert len(b["data"])==48
            data.append(b)
            records["sources"].append(dict(**tag,panel=v,draw=d,body=b["input"],
                **b["seen"],**b["output"],file=m.digest(dest)))
            for x in b["data"]:
                label=dict(**tag,**{s:r for s,r in x.items() if s not in ("origin","arms")})
                for origin,z in x["origin"].items():
                    records["signals"].append(dict(**label,source=origin,**z))
                for arm,z in x["arms"].items():
                    records["arms"].append(dict(**tag,panel=v,draw=d,what=x["what"],j=x["j"],
                            arm=arm,**z))
    if not (q/"result.json").is_file() or len(data)<4:
        return
    summary=get(q/"result.json")
    assert m.report(data,setting)==summary
    complete=int((q/"restart.json").is_file())
    if complete:
        assert get(q/"restart.json")==m.proof(q,summary)
    for dest,key in (("totals","totals"),("visibility","sources")):
        records[dest].extend(dict(**tag,restart=complete,**r) for r in summary[key])
    records["decisions"].append(dict(**tag,restart=complete,**summary["decision"],
               check=summary["checks"],result=m.digest(q/"result.json"),
               cleared=complete*summary["decision"]["passed"]))


def emit():
    records=defaultdict(list)
    for i in (1,2,3):
        for k in m.COURSES:
            for a in m.PARENTS:
                inspect(records,report.DATA,a,i,k)
    for key,rows in records.items():
        n=dict(signals=1536,arms=3840,settings=40).get(key,1400)
        for j in range(0,len(rows),n):
            dest="recto_"+key+"_%02d.csv"%(j//n+1)
            report.output(dest,rows[j:j+n])
            assert (report.HERE/"metrics"/dest).stat().st_size<950000
    print("RECTO",len(records["settings"]),len(records["signals"]),len(records["decisions"]))


if __name__=="__main__":
    emit()
