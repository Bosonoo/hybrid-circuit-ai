"""BARTER. Separately hashed examiner evidence. No intervention earns ordinary credit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_exchange as trial
import barter_interchange_counts as c
from barter_exchange import place,name,exam,fit,setup,verify,sha,pin,which
from worksheet_counts import tidy
from report import output


def collect(h,i,a):
    d=place(h,i,a)
    m=verify(d/"metadata.json")
    assert m["examiner"]==sha(Path(trial.__file__))and m["arm"]==a and m["seed"]==i
    cfg=verify(trial.room(h,i,a)/"model.json")
    assert m["source"]==pin(cfg)and cfg["model"]==m["model"]
    assert trial.MODES==c.MODES and trial.KINDS==c.KINDS
    index={}
    items=[]
    for u in exam.all_cases():
        tag=dict(seed=i,arm=a,**dict(zip(c.KEYS,which(u),strict=True)))
        x,restored=[verify(name(d,u,stage))for stage in ("exam","repeat")]
        assert x==restored and x["meta"]==pin(m) and x["case"]==pin(u)
        exam_hash,restore_hash=pin(x),pin(restored)
        index["/".join(map(str,which(u)))]=pin(x)
        for k in c.KINDS:
            for mode in c.MODES:
                z=x["data"][k][mode]
                ans=z["answer"]
                y=ans["ids"]
                assert len(y)==len(ans["attempt"])==len(ans["solo"])and ans["ended"]==(y[-1]==3)
                assert ans["bad"]==sum(v!=w for v,w in zip(y,ans["attempt"],strict=True))
                point=dict(**tag,kind=k,mode=mode,request=ans["query"],contact=ans["before"],
                          before=z["before"],peer=z["other"],after=z["after"],difference=z["difference"],
                          exam=exam_hash,repeat=restore_hash,stamp=pin(ans),sent=int(y[0]!=3),
                          pieces=len(y),symbol=pin(tidy(ans["text"])),ended=int(ans["ended"]),bad=ans["bad"],
                          raw=pin(ans["solo"][0]),firstpiece=pin(y[0]),route=ans["routes"][0])
                sender=u if mode=="self"else exam.partner(u,int(mode!="same"))
                items.append(dict(**point,**c.score(point,u,sender)))
    assert verify(d/"exam.json")==verify(d/"repeat.json")==index
    return dict(**m,exam=pin(index),repeat=pin(index),items=pin(items)),items


def report(h,plans):
    runs=[]
    items=[]
    for s in plans:
        i,a=s.split("/")
        rec,detail=collect(h,int(i),a)
        runs.append(rec)
        items.extend(detail)
    assert all(r in runs for r in c.rows("runs",c.STUDY))
    tables=dict(runs=runs,items=items,**c.aggregate(runs,items))
    for k,x in tables.items():
        for j in range(0,len(x),480):output(f"{c.STUDY}_{k}_{1+j//480:03d}.csv",x[j:j+480])
        assert x==list(c.rows(k,c.STUDY))
    c.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]),sys.argv[2:])
