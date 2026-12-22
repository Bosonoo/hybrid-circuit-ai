"""RESONANCER. Two source traces, fixed writer, only recorded alternative outcomes."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonancer_cell as live
import resonance_scores as first
import resonance_cell as rc
import provenance_checked as proof
import provenance_cases as second
import byheart_cell as base
import byheart_measure as grade
import report
from autograph_cases import STAGE,rows,N,PARENTS,FRESH,MODES,signature
from marginalia_measure import asks
from byheart_scores import old,H,read,digest,weights
from byheartr_scores import revision


def owner(tag,q,r):
    note=STAGE.get(tag)
    return [r["request"]]+([r[note]] if note else [])+[q[tag]]


def book(rails,p,points,panels):
    inputs={panel:(asks(panel),rows(panel),read(p/(panel+".private"))) for panel in panels}
    out=[]
    for s in points:
        panel,e,j,d=s["panel"],s["event"],s["j"],s["draw"]
        q,cases,drafts=inputs[panel]
        prefix=drafts[str(d)][e]["direct"][j]
        assert s["direct_reply"]==signature(prefix)
        other={"hypothesis":"change","change":"hypothesis"}.get(e,e)
        a=live.contact(rails,owner(e,q,cases[j]),owner(other,q,cases[j]),prefix["text"][:rc.CAP])
        out.append(dict(s,**a))
    return out


def prior(rails,actor,i):
    p=old.folder(H,actor,i)
    other=revision.folder(H,actor,i)
    cfg=old.design(H,actor,i)
    assert cfg==read(p/"settings.json")
    assert read(p/"restart.json")["source"]==digest(p/"result.json")
    newer=revision.settings(H,actor,i)
    assert newer==read(other/"settings.json") and revision.replay(other)==read(other/"restart.json")
    ref=read(p/"fit.json")
    u=base.tables()
    practice,raw,_,a=first.panels(p,other,cfg,[],actor,i,u,rails,None,"practice")
    assert ref==old.course(p,raw,i)
    same=grade.heads(practice["word"])["aligned"]
    result,_,later=revision.verified(H,actor,i,newer,ref["weights"],read)
    assert result==read(other/"result.json")
    test,raw,plus,b=first.panels(p,other,cfg,later,actor,i,u,rails,ref["weights"],"test")
    assert old.confirmed(p,raw,ref["weights"],i)==read(p/"result.json")
    return (book(rails,p,practice["word"],MODES),book(rails,p,test["word"],FRESH),
            book(rails,p,plus["word"],FRESH),same,signature(a+b))


def contrast(rails,actor,i):
    p=proof.folder(H,actor,i)
    meta=read(p/"settings.json")
    assert proof.verification(H,actor,i,p,read)[0]==read(p/"result.json")
    assert proof.replay(p)==read(p/"restart.json")
    out=[]
    for panel in FRESH:
        full=read(p/(panel+".private"))
        prompt=rows(panel)
        for (v,d,f,t,j),x,s in proof.retrieve(H,actor,i,panel,p,meta,read):
            assert v==panel
            r=full["trials"][str(d)+"_"+f+"_"+t]
            prefix=r["replies"]["direct"][j]
            assert signature(prefix)==s["direct_reply"]
            generated=[full["opened"][str(d)][j]["text"],r["ack"][j]["text"]]
            if r["aside"] is not None:
                generated.append(r["aside"][j]["text"])
            word=prefix["text"][:rc.CAP]
            z,_,_=rc.probe(rails,word)
            sim=rc.signal(live.field(rails,generated),z)
            def turns(which):
                msg,supplement,q=second.messages(panel,f,which)
                return [prompt[j]["request"],msg[j]]+([supplement] if supplement else [])+[q]
            peer="commit" if t=="suggest" else "suggest"
            extra=live.contact(rails,turns(t),turns(peer),word)
            y=dict(panel=v,draw=d,event=t,frame=f,j=j,sim=sim,
                   **dict(zip(base.FIELDS,x[:7],strict=True)),**extra)
            for k in ("direct","own"):
                y[k]=s[k]
                y[k+"_reply"]=s[k+"_reply"]
                y[k+"_stale"]=int(t=="commit" and s["eligible"] and s[k+"_old"])
                y[k+"_imagined"]=int(t=="suggest" and s["eligible"] and s[k+"_new"])
            out.append(y)
    assert len(out)==384
    return out,digest(p/"result.json")


def match(q,cases):
    by={}
    for s,r in zip(q,cases,strict=True):
        if s["event"] in ("suggest","commit","hypothesis","change"):
            key=(s["panel"],s["j"],s["draw"])
            tag=int(s["event"] in ("commit","change"))
            pair=by.setdefault(key,[None,None])
            assert pair[tag] is None
            pair[tag]=r
    assert len(by)==48 and all(a and b for a,b in by.values())
    return live.paired(list(by.values()))


def panel(table,tag,edition,q,fit):
    info=dict(**tag,edition=edition)
    values=live.outputs(q,fit)
    cross=edition in second.TEST
    tasks=("*","suggest","commit") if cross else ("*","primary",*grade.EVENTS)
    for j,s in enumerate(q):
        entry=dict(**info,panel=s["panel"],j=s["j"],draw=s["draw"],event=s["event"],
            **{k:s[k] for k in ("owner","sim","opposite","misaligned","length","limited","none",
            "direct","own","direct_reply","own_reply")})
        for method,v in values.items():
            level=float(v[j])
            entry[method+"_level"]=level
            entry[method+"_selected"]=int(level>0.)
        table["signals"].append(entry)
    summary={}
    for method,v in values.items():
        out=[live.choice(s,x) for s,x in zip(q,v,strict=True)]
        both=match(q,out)
        totals={}
        for task in tasks:
            g=[r for r,s in zip(out,q,strict=True) if task=="*" or s["event"]==task or
                     (task=="primary" and s["event"] in grade.PRIMARY)]
            totals[task]=live.total(g)
            table["outcomes"].append(dict(**info,method=method,task=task,
                **totals[task],verification=signature(g)))
        table["pairs"].append(dict(**info,method=method,**both))
        summary[method]=(totals,both)
    return summary,signature({k:z.tolist() for k,z in values.items()})


def run(table,a,i):
    tag=dict(arm=a,seed=i)
    rails=rc.alphabet()
    practice,held,fixed,old_weights,source=prior(rails,a,i)
    fit=live.learn(practice)
    assert np.array_equal(fit["writer"],old_weights)
    for k,w in fit.items():
        table["coefficients"].extend(dict(**tag,method=k,idx=j,slope=float(t)) for j,t in enumerate(w))
    table["course"].extend(dict(**tag,panel=r["panel"],event=r["event"],draw=r["draw"],j=r["j"],
       **{k:r[k] for k in (*base.FIELDS,"sim","owner","misaligned","opposite","direct","own","limited","none")})
                      for r in practice)
    old_scores,decisions=panel(table,tag,"old",held,fit)
    revised,same=panel(table,tag,"release",fixed,fit)
    assert decisions==same
    extras,companion=contrast(rails,a,i)
    tests=[]
    for f in second.TEST:
        subset=[r for r in extras if r["frame"]==f]
        assert len(subset)==96
        z,_=panel(table,tag,f,subset,fit)
        tests.append(z["joint"][1]["passed"])
    baseline=old_scores["writer"][0]
    joint=old_scores["joint"][0]
    stale=baseline["change"]["stale"]
    new=joint["change"]["stale"]
    half=int(new*2<=stale)
    other=max(old_scores[m][0]["*"]["charged"] for m in ("writer","rotated","peak"))
    margin=joint["*"]["charged"]-other
    retained=min(u["joint"][0]["primary"]["correct"]-u["joint"][0]["primary"]["direct"]
                 for u in (old_scores,revised))
    loss=joint["change"]["lost"]
    imagined=joint["hypothesis"]["imagined"]
    safe=int(half and loss<=2 and imagined<=2 and margin>=20 and retained>=-2)
    table["fits"].append(dict(**tag,opening=source,transfer=companion,release_decisions=same,
          contact=signature(weights(fit)),ridge=base.RIDGE,cost=base.COST,keep=rc.KEEP,width=rc.WIDTH,
          letters=rc.SEED,shift=rc.TURN,cap=rc.CAP,script=digest(Path(__file__)),
          circuit=digest(Path(live.__file__)),first=digest(Path(first.__file__)),
          old_stale=stale,joint_stale=new,half=half,lost=loss,imagined=imagined,margin10=margin,
          retained=retained,qualified=safe,transfer_passes=sum(tests),passed=int(safe and all(tests))))
    print(a,i,stale,new,loss,imagined,margin,retained,tests,flush=True)


def emit():
    torch.set_num_threads(1)
    t=defaultdict(list)
    for i in (1,2,3):
        for actor in PARENTS:
            run(t,actor,i)
    assert len(t["fits"])==9 and len(t["signals"])==9*(672+384)
    proof={}
    for k,items in t.items():
        for j in range(0,len(items),1080):
            fn="resonancer_"+k+"_%02d.csv"%(j//1080+1)
            report.output(fn,items[j:j+1080])
            p=report.HERE/"metrics"/fn
            assert p.stat().st_size<950000
            proof[fn]=digest(p)
    print("RESONANCER",len(proof),signature(proof))


if __name__=="__main__":
    emit()
