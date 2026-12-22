"""CLOSEREAD. Check stored masks, ink, unaltered answer equality and disclosures."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import closeread_run as m
from closeread_run import (task,read,signature,digest,old,desk,source,N,PARENTS,COURSE)


def take(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i):
    p=m.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    tag=dict(actor=a,seed=i)
    cfg=take(p/"settings.json")
    assert cfg==m.settings(h,a,i,take)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
           setup=digest(p/"settings.json"),files=signature(cfg["code"])))
    t["code"].extend(dict(**tag,part=f,sha256=s) for f,s in cfg["code"].items())
    groups=[]
    for v in task.SPLIT:
        for d in (0,1):
            y=p/(v+str(d)+".json")
            if not y.is_file():
                continue
            z=take(y)
            assert z["proof"]==digest(y.with_suffix(".private"))
            raw=read(y.with_suffix(".private"))
            book=source.ending.original(h,a,i,COURSE)/(v+".json")
            assert take(book)["proof"]==digest(book.with_suffix(".private"))
            docs=read(book.with_suffix(".private"))
            pages=[old.task.texts(v,seq,task.cases(v))["own"] for seq in docs]
            original,control=m.recorded(h,a,i,v,d,take)
            q=source.folder(h,a,i,COURSE)/(v+str(d)+".json")
            assert take(q)["proof"]==digest(q.with_suffix(".private"))
            before=read(q.with_suffix(".private"))
            flags={role:[bool(x["access"]) for x in before[role]["contacts"]] for role in task.ROLES}
            assert flags==raw["look"]
            images={}
            for j in range(N):
                fields=task.panel(pages[d][j],pages[1-d][j],j)
                for mode,value in fields.items():
                    r=next(x for x in z["rows"] if x["j"]==j and x["window"]==mode)
                    fields0={key:r[key] for key in ("exact","valid","image","signal","length")}
                    assert fields0["image"]==signature(value) and len(value)==fields0["length"]
                    if fields0["exact"]:
                        assert fields0["signal"]==signature([ord(t)-32 for t in value])
                    if mode in ("own","blank","other"):
                        assert fields0["signal"]==before["name"]["read"][mode][j]["symbols"]
                    images[mode,j]=fields0
            assert z["rows"]==task.grades(v,d,docs,raw["answers"],original,control,flags,images)
            assert z["denial"]==sum(control[j,"deny"]["text"]==original["name"]["direct"][j]["text"]
                                 for j in range(N))
            groups.append(z)
            t["items"].extend(dict(**tag,**r) for r in z["rows"])
            t["evidence"].append(dict(**tag,panel=v,draw=d,proof=z["proof"],denied=z["denial"],
                    file=digest(y),flags=signature(flags)))
    if len(groups)==4 and (p/"result.json").exists():
        result=take(p/"result.json")
        assert result==m.finish(cfg,groups)
        replay=int((p/"restart.json").exists())
        if replay:
            assert take(p/"restart.json")==m.proof(p,result)
        t["windows"].extend(dict(**tag,**r,restart=replay,denied_match=result["denial"],
            run=digest(p/"result.json")) for r in result["counts"])


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(t,report.DATA,a,i)
    for key,rows in t.items():
        n=1600
        for j in range(0,len(rows),n):
            name="closeread_"+key+"_%02d.csv"%(1+j//n)
            report.output(name,rows[j:j+n])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("CLOSEREAD",len(t["settings"]),len(t["items"]),len(t["windows"]))


if __name__=="__main__":
    emit()
