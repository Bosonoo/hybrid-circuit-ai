"""AMMETER. Verify native answers, score receipts, then release numeric contrasts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ammeter_run as run
import ammeter_counts as counts
from ammeter_run import (base,math,home,verify,groups,episodes,setup,trace_file,sha,pin)
from report import output


def collect(h,i,a):
    d=home(h,i,a)
    meta=verify(d/"setup.json")
    assert meta["seed"]==i and meta["arm"]==a and meta["reader"]==sha(Path(run.__file__))
    assert meta["math"]==sha(Path(math.__file__)) and meta["examiner"]==sha(Path(base.__file__))
    book=run.room(h,i,a)
    cfg=verify(book/"model.json")
    assert pin(cfg)==meta["source"] and cfg["model"]==meta["model"] and cfg["runner"]==sha(Path(run.trial.__file__))
    answers=[]
    shapes=[]
    index={}
    for g in groups():
        x,y=[verify(trace_file(d,g,stage))for stage in ("exam","repeat")]
        assert x==y and x["group"]==list(g)and x["meta"]==pin(meta)
        index["/".join(map(str,g))]=pin(x)
        p,j,f=g
        tag=dict(seed=i,arm=a,panel=p,j=j,first_order=f,exam=pin(x),repeat=pin(y))
        assert len(x["data"]["answers"])==8 and set(x["data"]["signals"])==set(math.SITES)
        for u in episodes(*g):
            v,r=u["voice"],u["rev"]
            q=base.look(book,cfg,u,"exam")
            z=base.look(book,cfg,u,"repeat")
            assert q["digest"]==z["digest"] and q["proof"]==z["proof"]
            for w,k in enumerate(("left","right")):
                observation=x["data"]["answers"][v*4+2*r+w]
                ans=q["proof"]["data"]["log"][k]
                assert observation["case"]==pin(u)and observation["answer"]==pin(ans)
                label=counts.c.tidy(u["answers"][5+w])
                good=int(ans["ended"]and not ans["bad"]and counts.c.tidy(ans["text"])==label)
                answers.append(dict(**tag,voice=v,rev=r,person=w,ok=good,**observation))
        for k in math.SITES:
            shapes.append(dict(**tag,site=k,**x["data"]["signals"][k]))
    assert index==verify(d/"exam.json")==verify(d/"repeat.json")
    job=dict(**meta,exam=pin(index),repeat=pin(index),readings=pin(answers),geometry=pin(shapes))
    return job,answers,shapes


def report(h,plans):
    tables={k:[]for k in counts.RAW}
    for p in plans:
        i,a=p.split("/")
        job,answers,shapes=collect(h,int(i),a)
        tables["jobs"].append(job)
        tables["readings"].extend(answers)
        tables["geometry"].extend(shapes)
    assert all(r in tables["jobs"]for r in counts.rows("jobs",counts.STUDY))
    tables.update(counts.aggregate(**tables))
    for k,v in tables.items():
        for j in range(0,len(v),320):output(f"{counts.STUDY}_{k}_{j//320+1:03d}.csv",v[j:j+320])
        assert list(counts.rows(k,counts.STUDY))==v
    counts.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]),sys.argv[2:])
