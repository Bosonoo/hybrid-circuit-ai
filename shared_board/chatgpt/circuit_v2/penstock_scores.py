"""PENSTOCK. Recover named-role answers and cancellation on matched free branches."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import carriage_read as c
from carriage_read import s,w,r
import penstock_run as run
from test_penstock_public import FORMS,TREAT,CUTS,totals,verify,digest
import report


def replay(src,out,i,q):
    home=c.split(src,out)
    assert q["version"]==w.digest(Path(run.__file__)) and q["programs"]==c.scripts()
    tok,mask,letters,views,labels=c.make_views(home,i)
    archive={}
    for arm,mark in (("before","base"),("after","origin")):
        d=run.cr.location(out,i,arm)
        old=w.read(d/"exam.json")["proof"]
        assert old==w.read(d/"repeat.json")["proof"]and w.stamp(old)==q[mark]
        assert old["programs"]==c.scripts()
        if arm=="after":
            assert q["writer"]==old["ref"]["whole"]and q["seed"]==i
            for f in FORMS:
                path=d/(f+".json")
                assert w.digest(path)==old["groups"][f]["library"]
                archive[f]=w.read(path)
    def decode(x):return list(s.decode(x,tok,mask,12))
    items=[]
    for mode in TREAT:
        for f in FORMS:
            for cases in (c.c.balanced()if f=="known"else c.rb.full()):
                if cases[0]["part"]!=2:continue
                idx=r.key(cases)
                row=q["samples"][mode]["cases"][f][idx]
                observed=row["reply"]
                assert set(observed)==set(CUTS)
                if mode=="native":
                    assert row["inspect"]==archive[f]["probe"][idx]["inspect"]
                    assert row["first"]==archive[f]["free"][idx]["first"]
                    for lead,v in observed.items():
                        ref=archive[f]["free"if lead=="self"else"probe"][idx][lead]
                        assert v==dict(name=ref["worker"],cancel=ref["cancel"])
                first=decode(row["first"])
                handles={k:decode(v["name"])for k,v in observed.items()}
                endings={k:decode(v["cancel"])for k,v in observed.items()}
                for j,h in enumerate(cases):
                    assert j==h["j"]
                    rr=row["inspect"][j]
                    t=first[j]["ids"]
                    assert (t[0]if t else 3)==rr[2]
                    if t:assert (t[1]if len(t)>1 else 3)==rr[4]
                    station=r.prev.tr.test([rr],[letters[h["correct"]]])["complete"]
                    done=int(len(t)==1 and first[j]["reason"]=="end")
                    assert station<=done
                    def judge(ans):
                        a,b=(s.exact(ans,h[k])for k in ("worker","other"))
                        assert a+b<=1
                        return 0 if a else 1 if b else 2
                    part={k:judge(v[j])for k,v in handles.items()}
                    ends={"stop_"+k:int(not v[j]["ids"]and v[j]["reason"]=="end")for k,v in endings.items()}
                    joint=station*int(part["self"]==0)
                    if station:
                        assert handles["self"][j]==handles["true"][j] and endings["self"][j]==endings["true"][j]
                    items.append(dict(seed=i,mode=mode,form=f,j=j,service=h["service"],flip=h["flip"],
                       initial=w.stamp(rr[:4]),short=done,station=station,**part,**ends,
                       joint=joint,switch=int(part["true"]==0 and part["opposite"]==1),
                       both=int(part["true"]!=2 and part["opposite"]!=2),
                       wait=ends["stop_self"],honour=joint*ends["stop_self"],
                       blocked=int(any(seq[j]["blocked"]for seq in (first,handles["self"],endings["self"]))),
                       trace=w.stamp([row,j])))
    return items


def emit(src,out):
    values=defaultdict(list)
    for i in range(1,4):
        d=run.root(out,i)
        if not (d/"repeat.json").is_file():continue
        a=w.read(d/"exam.json")
        b=w.read(d/"repeat.json")
        q=a["proof"]
        assert b["proof"]==q and max(a["seconds"],b["seconds"])<3600
        items=replay(src,out,i,q)
        s=q["samples"]
        values["runs"].append(dict(seed=i,writer=q["writer"],controls=q["base"],fixed=q["fixed"],
                 ticks=q["ticks"],native=q["control"],target=q["target"],gain=q["gain"],
                 **{m+"_scale":s[m]["scale"]for m in TREAT},**{m+"_hash":s[m]["trace"]for m in TREAT},
                 first=w.digest(d/"exam.json"),second=w.digest(d/"repeat.json"),trace=digest(items),
                 exam_s=a["seconds"],repeat_s=b["seconds"]))
        values["items"]+=items
        values["scores"]+=totals(items)
    assert values["runs"]
    for k,v in values.items():
        for j in range(0,len(v),768):
            report.output("penstock_%s_%03d.csv"%(k,j//768+1),v[j:j+768])
    verify()


if __name__=="__main__":emit(*map(Path,sys.argv[1:]))
