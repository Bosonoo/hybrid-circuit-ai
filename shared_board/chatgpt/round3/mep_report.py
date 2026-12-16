"""R3MEP. Paired ABA outcomes from saved actions. No fitted weights needed."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from mep_exam import (CODE,TAGS,OUT,load,SALT,PAGES,materials,TEST,BANK,ROWS)
from mep_fit import PRACTICE,UPDATES,BATCH
from mep_model import ARMS
from canvas_report import write

BLOCK=TEST//4
CONTROL=("none","sham","reset","exchange","swapped")


def decode(value,*shape):
    assert value.startswith("x") and set(value[1:])<=set("012")
    z=np.frombuffer(value[1:].encode("ascii"),np.uint8)-48
    return z.astype(int).reshape(*shape)


def block(x):
    return x.astype(float).reshape(BLOCK,-1).mean(-1)


def both(x):
    # Within a quartet two adjacent trials vary only A, B stays fixed.
    return x.reshape(-1,2).all(-1).reshape(BLOCK,2).mean(-1)


def parse(d,material,mode):
    w,other,foil,word,stamp=material
    assert d["proof"]==stamp
    act=decode(d["actions"],TEST,3)
    forced=decode(d["forced"],TEST,3)
    alt=decode(d["alternate"],TEST)
    copied=decode(d["letters"],TEST,3)
    assert forced.min()>=1 and copied.max()<=1 and len(d["bank"])==32
    truth=w.facts.numpy()
    target=w.goal.numpy()
    change=truth[:,0]!=truth[:,1]
    kept=truth==1
    yes=truth==2
    ok=act==target
    seq=ok.all(-1)
    donor=target[np.arange(TEST)^1]
    follows=(act==donor).all(-1)
    absent=mode in ("none","sham")
    if absent:
        assert (act==act[np.arange(TEST)//4*4]).all()
        assert (forced==forced[np.arange(TEST)//4*4]).all()
    data=dict(accuracy=block(ok),start=block(ok[:,0]),second=block(ok[:,1]),
              back=block(ok[:,2]),sequence=block(seq),pair=both(seq),
              wait=block(act==0),forced=block(forced==truth),other=block(alt==foil.numpy()),
              donor=both(follows),letters=block(copied),return_wait=block(act[:,2]==0),
              damage=block((act==2)[kept]),missed=block((act!=2)[yes]),
              opposite=block(seq[change]),same=block(seq[~change]))
    if mode=="away":
        assert d["snapshot"][0]==BANK*ROWS*4 and len(d["snapshot"][1])==32
        hit,wrong=(decode(d[k],TEST,3,3,3) for k in ("effect","wrong"))
        assert max(hit.max(),wrong.max())<=1
        data.update(effects=block(hit),future=block(hit[:,:,:,-1]),incorrect_action=block(wrong),
                    effect_gain=block(hit-wrong))
    assert all(x.shape==(BLOCK,) and np.isfinite(x).all() for x in data.values())
    return data


def table_row(meta,observed,intervals):
    row=dict(meta)
    bootstrap=np.random.default_rng(meta["salt"]+56779)
    w=bootstrap.multinomial(BLOCK,np.full(BLOCK,1./BLOCK),2000)
    x=np.stack(list(observed.values()),1)
    y=w @ x*(100./BLOCK)
    lo,hi=np.percentile(y,[2.5,97.5],axis=0)
    for k,(key,v) in enumerate(observed.items()):
        row[key]=float(v.mean()*100.)
        intervals.append(dict(**meta,quantity=key,mean=row[key],lo=lo[k],hi=hi[k]))
    return row


def judge(rows):
    def get(panel,name):
        return float(100*rows[panel][name].mean())
    assert get("none","forced")==50
    assert get("sham","pair")==0
    threshold=dict(pair=(get("away","pair"),80),
                 gain=(get("away","pair")-get("sham","pair"),50),
                 damage=(100-get("away","damage"),95),
                 other=(get("away","other"),80),
                 wait=(get("none","wait"),90),
                 retention=(get("fixed","accuracy"),90),
                 donor=(min(get("exchange","donor"),get("swapped","donor")),75))
    return [k for k,(v,bound) in threshold.items() if v<bound-1.e-8]


def grade(code=CODE,tags=TAGS,salts=SALT,arms=ARMS,updates=UPDATES,examples=PRACTICE):
    torch.set_num_threads(1)
    root=OUT/code
    fits={tag:load(root/(tag+"_fit.json")) for tag in tags}
    worlds={s:materials(s) for s in salts}
    seeds=sorted({int(tag[2:]) for tag in tags})
    assert set(tags)=={f+a+str(seed) for seed in seeds for a in arms for f in "CG"}
    for seed in seeds:
        group=[doc for k,doc in fits.items() if int(k[2:])==seed]
        assert len({v["practice"]["observations"] for v in group})==1
        for part in ("AB","CDFHS"):
            assert len({v["practice"]["whole"] for v in group if v["tag"][1] in part})<=1
        for family in "CG":
            assert len({v["initial"] for v in group if v["tag"][0]==family})==1
        sizes=[v["parameters"] for v in group]
        assert max(sizes)/min(sizes)<1.01
    data={}
    main=[]
    panel=[]
    timing=[]
    intervals=[]
    contrast=[]
    for tag,fit in fits.items():
        doc=load(root/(tag+"_test.json"))
        assert doc["model"]==fit["model"]!=fit["initial"] and doc["tag"]==fit["tag"]==tag
        assert fit["steps"]==updates==sum(c["updates"] for c in fit["curve"])
        assert fit["examples"]==examples and fit["batch"]==BATCH
        assert len(doc["latency_ns"])==95 and min(doc["latency_ns"])>0
        stamp=dict(model=tag[:2],seed=int(tag[2:]))
        a,b,c=np.percentile(doc["latency_ns"],[50,95,99])/1.e6
        timing.append(dict(**stamp,parameters=fit["parameters"],bytes=BANK*ROWS*4,
                           seconds=fit["seconds"],peak=fit["peak"],p50=a,p95=b,p99=c))
        for s,w in worlds.items():
            page=doc["panels"][str(s)]
            assert set(page)==set(PAGES)
            assert page["exchange"]==page["swapped"]
            for key in ("actions","letters","forced"):
                assert (decode(page["reset"][key],TEST,3)[:,:2]==decode(page["away"][key],TEST,3)[:,:2]).all()
            by={k:parse(page[k],w[k],k) for k in PAGES}
            missed=judge(by)
            for k,scores in by.items():
                data[tag,s,k]=scores
                meta=dict(**stamp,salt=s,style=k)
                if k=="away":
                    primary=table_row(meta,scores,intervals)
                    for name,values in page[k]["dispersion"].items():
                        primary[name+"_rms"],primary[name+"_rank"]=values
                    primary.update(passed=int(not missed),failed="|".join(missed))
                    main.append(primary)
                    panel.append({name:value for name,value in primary.items()
                                  if name in set(meta)|set(by["fixed"])})
                else:
                    panel.append(table_row(meta,scores,intervals))
        print(tag,[round(v["pair"],1) for v in main[-len(salts):]],[v["failed"] for v in main[-len(salts):]])
    # All differences use exactly the same held histories and quartet draws.
    compare=("CA","DB","DC","BA","DF","CF","DH","DS","CS","CH")
    for a,b in compare:
        if a not in arms or b not in arms:
            continue
        for f in "CG":
            for seed in seeds:
                for s in salts:
                    left,right=f+a+str(seed),f+b+str(seed)
                    for k in ("fixed","away","familiar","new","order","four"):
                        difference={q:data[left,s,k][q]-data[right,s,k][q] for q in
                                ("pair","accuracy","damage","other")}
                        delta=[]
                        table_row(dict(model=f,seed=seed,salt=s,style=k),difference,delta)
                        contrast.extend(dict(**v,first=a,second=b) for v in delta)
    write(root/"per_panel.csv",main)
    write(root/"controls.csv",panel)
    write(root/"timing.csv",timing)
    write(root/"intervals.csv",intervals)
    write(root/"comparisons.csv",contrast)


if __name__=="__main__":
    grade()
