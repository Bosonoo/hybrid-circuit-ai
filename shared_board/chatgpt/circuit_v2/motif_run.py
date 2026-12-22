"""MOTIF. Use only completed and independently restarted SCRIPTORIUM open drafts."""
from pathlib import Path
import argparse
import time
import sys
from collections import defaultdict
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import motif_cell as m
import scriptorium_roll_scores as old
from scriptorium_roll_scores import H,take,signature,digest,run,PARENTS
FILES=("motif_run","motif_cell","flyleaf_cell","resonance_cell","scriptorium_cases",
       "scriptorium_run","scriptorium_roll_scores","selfname_cases")


def folder(a,i):
    return H/("v2motif"+a+str(i))


def origin(a,i):
    return run.folder(H,a,i,"open","graph")


def spec(a,i):
    root=origin(a,i)
    cfg=take(root/"settings.json")
    assert cfg["hold"]==old.lock() and cfg["alphabet"]==digest(H/"v2books/edition1/alphabet.json")
    assert take(root/"restart.json")==old.proof(root,"open",take)
    return dict(actor=a,seed=i,parent=digest(root/"restart.json"),panel=digest(root/"settings.json"),
        body=cfg["body"],source=signature({v:digest(root/(v+".json")) for v in m.TRAIN+m.HELD}),
        design=signature([m.TRAIN,m.HELD,m.INSERT,m.NEW,m.WORD.pattern,m.TITLE.pattern]),
        rate=m.fly.DROP,turn=m.rc.TURN,ridge=m.RIDGE,before=m.CUT,width=m.W,local=m.LOCAL,
        seed_letters=m.rc.SEED,arms=list(m.ARMS),numpy=str(np.__version__),
        scripts={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def checksum(a):
    return sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()


def donor(rails,b):
    head=m.history(rails,b.get("opening",{}).get("text",""))
    text=b["story"]["text"]
    for idx,x in enumerate(m.WORD.finditer(text)):
        if idx>=m.CUT:
            break
        head=m.step(rails,head,x.group())
    return head


def panel(rails,p,codec,v):
    docs,items,record=old.verify(p,v,take)
    old.checks(docs,codec,v)
    tasks=old.cases(v)
    names=[[old.named(v,t,b) for t,b in zip(tasks,draw,strict=True)] for draw in docs]
    out=[]
    for d,books in enumerate(docs):
        for j,b in enumerate(books):
            name,twin=names[d][j],names[1-d][j]
            earlier=b.get("opening",{}).get("text","")
            story=b["story"]["text"]
            alt=donor(rails,docs[1-d][j])
            insert=(m.INSERT if v in m.TRAIN else m.NEW)[j%4]
            z=m.trial(rails,earlier,story,name,twin,alt,insert)
            distinct=int(bool(name and twin and name!=twin))
            assert distinct==items[d*old.N+j]["different"]
            info=dict(panel=v,draw=d,j=j,named=int(bool(name)),distinct=distinct,
                 finished=int(b["story"]["reason"]=="end"),book=signature(b),
                 signals=checksum(z["normal"]),locations=checksum(z["positions"]),
                 rivals=checksum(z["sites"]) if z["eligible"] else "",
                 extra=checksum(z["intermediate"]) if z["eligible"] else "")
            out.append((info,z))
    assert len(out)==24
    return out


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
    def collect(group):
        return [q for v in group for q in panel(rails,p,codec,v)]
    practice=collect(m.TRAIN)
    w=fit(practice)
    first=report(practice,w)
    final=report(collect(m.HELD),w)
    return dict(settings=signature(s),calibration=w,practice=first,held=final)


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
