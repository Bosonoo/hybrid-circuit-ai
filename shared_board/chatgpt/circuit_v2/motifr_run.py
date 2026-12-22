"""MOTIFR. Reuse the exact time and word of every registered one-word perturbation."""
from pathlib import Path
import argparse
import time
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_run as parent
import motifr_cell as m
from motif_run import old,H,take,signature,digest,run,PARENTS,origin,checksum

FILES=("motifr_run","motifr_cell","scriptorium_fit","book_reply")


def folder(a,i):
    return H/("v2motifr"+a+str(i))


def spec(a,i):
    p=parent.folder(a,i)
    q=parent.spec(a,i)
    assert q==take(p/"settings.json")
    d=take(p/"result.json")
    assert d["settings"]==signature(q) and take(p/"restart.json")==parent.repeat(p,d)
    base=run.old.fitted(H,a,i,"open")
    label=take(base/"approved.json")
    model=take(origin(a,i)/"settings.json")
    assert model["source"]==label["checkpoint"] and model["body"]==label["flat"]==q["body"]
    assert model["alphabet"]==take(base/"settings.json")["alphabet"]
    return dict(actor=a,seed=i,source=signature(q),parent=digest(p/"restart.json"),
         body=q["body"],checkpoint=label["checkpoint"],size=m.COUNT,padding=m.OFFSET,
         salt=m.SALT,ridge=m.RIDGE,arms=list(m.ARMS),numpy=str(np.__version__),
         code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def load(a,i,s):
    p=run.old.fitted(H,a,i,"open")
    k=run.old.STEPS
    assert s["checkpoint"]==digest(p/("u%06d.pt"%k))
    packet=run.old.training.retrieve(p,take(p/"settings.json"),k)
    assert packet["weights"]==s["body"]
    table=packet["model"]["base.embedding.weight"][:,:m.COUNT].double().numpy().copy()
    return table


def fit(practice):
    weights={}
    for arm in m.ARMS:
        w,t=m.fit([z for _,z in practice],arm)
        weights[arm]=dict(w=w.tolist(),threshold=t,width=len(w),proof=signature([w.tolist(),t]))
    return weights


def report(panels,w):
    table=[]
    totals={}
    for arm in m.ARMS:
        a=w[arm]
        weight=np.array(a["w"])
        records=[dict(arm=arm,**info,**m.analyze(z,arm,weight,a["threshold"])) for info,z in panels]
        table.extend(records)
        totals[arm]=m.total(records)
    return dict(trials=table,summary=totals,threshold=m.qualify(totals))


def conduct(a,i,s):
    p=origin(a,i)
    codec=old.Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    rails=m.rc.alphabet()
    previous=take(parent.folder(a,i)/"result.json")
    model=m.Codes(codec,load(a,i,s))
    vocab={"natural":set(),"positive":set()}

    def collect(group,stage):
        base=[]
        result=[]
        held=stage=="held"
        for v in group:
            source=parent.panel(rails,p,codec,v)
            base.extend(source)
            docs,_,_=old.verify(p,v,take)
            for info,z in source:
                j=info["j"]
                d=info["draw"]
                k=docs[d][j]
                other=old.named(v,old.cases(v)[j],docs[1-d][j])
                phrase=(m.NEW if held else m.INSERT)[j%4]
                plan,extra=m.project(model,z,k["story"]["text"],
                    bool(m.WORD.search(k.get("opening",{}).get("text",""))),other,phrase,vocab,held)
                result.append((dict(info,**extra,lexical=checksum(plan["normal"])),plan))
        assert parent.report(base,previous["calibration"])==previous[stage]
        if not held:
            assert parent.fit(base)==previous["calibration"]
        return result

    practice=collect(m.TRAIN,"practice")
    w=fit(practice)
    first=report(practice,w)
    final=report(collect(m.HELD,"held"),w)
    for label,d in (("practice",first),("held",final)):
        for k in ("fixed","never"):
            assert previous[label]["summary"][k]==d["summary"][k]
    return dict(settings=signature(s),calibration=w,practice=first,held=final,
         seen={k:len(v) for k,v in vocab.items()},lexical=checksum(model.table))


def repeat(p,d):
    return dict(result=digest(p/"result.json"),course=signature(d["calibration"]),
        practice=signature(d["practice"]),held=signature(d["held"]),
        starts=sum(len(d[k]["trials"])//len(m.ARMS) for k in ("practice","held")))


def put(p,data,restart=False):
    if not p.exists():
        assert not restart
        run.store(p,data)
    assert run.read(p)==data


def main(a,i,restart):
    now=time.perf_counter()
    s=spec(a,i)
    p=folder(a,i)
    p.mkdir(exist_ok=True)
    put(p/"settings.json",s,restart)
    d=conduct(a,i,s)
    put(p/"result.json",d,restart)
    if restart:
        put(p/"restart.json",repeat(p,d))
    scope=d["held"]
    print(a,i,"repeated" if restart else "run",scope["summary"]["full"],scope["threshold"],
          round(time.perf_counter()-now,2))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("actor",choices=PARENTS)
    cmd.add_argument("seed",type=int,choices=(1,2,3))
    cmd.add_argument("--restart",action="store_true")
    args=cmd.parse_args()
    main(args.actor,args.seed,args.restart)
