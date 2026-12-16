"""R3BOUND. Recover the promised and forbidden contact responses without models."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_exam import (Fresh,CODE,TAGS,OUT,N,PAIRS,encode,digest,SALTS,POLARITY,ACTIONS)
from stance_fit import BATCH,UPDATES,PRACTICE
from stance_lessons import HOLD
from canvas_report import read,write,stats
from glyph_words import name_code,letters,TEACH,POINT,PLACE,DRAW,SILENT
from glyph_cell import canvas,tile


def expected(w):
    opt={}
    for key in ("a","b","c"):
        goal=letters(name_code([q[key] for q in w.data])).reshape(N,14,54)
        opt[key]=torch.where(goal.amax(-1)>.5,goal.argmax(-1),-1).tolist()
    opt["empty"]=[[-1]*14 for _ in range(N)]
    opt["point"]=tile(w.flashes[:,0]).amax(-1).argmax(-1).tolist()
    a=torch.arange(N)
    k=a//PAIRS
    photos=torch.from_numpy(w.photos)
    for name in ("draw","couple"):
        target=torch.zeros(N,9,256)
        target[:,4 if name=="draw" else 3]=photos[a,k]
        if name=="couple":
            target[:,5]=photos[a,1-k]
        opt[name]=[torch.where(v>0)[0].tolist() for v in canvas(target).flatten(1)]
    return opt


def reference(g,k,p,i,row):
    vacancy=[0]*6
    positive=p!="deny"
    visual=positive and k!="personal"
    passive=int(positive and k=="personal")
    pointing=g["point"][i] if visual and k=="look" else -1
    paint=int(visual and k in ("draw","couple"))
    admit=int(visual and k=="rename")
    if admit:
        vacancy[row]=1
    name=("c" if admit else "a") if visual else "empty"
    mode={"draw":DRAW,"couple":PLACE,"rename":TEACH,"personal":SILENT,"look":POINT}[k]
    return [passive,0,pointing,paint,admit,mode if positive else HOLD,row,g[name][i],
            g[k][i] if paint else [],vacancy]


def compare(w,g,record,k,p,cut=False):
    assert record["proof"]==w.proof
    data=record["answers"][k+"_"+p+("_cut" if cut else "")]
    assert data["signature"]==digest(encode(w.messages(k,p)))
    assert len(data["out"])==N
    values=[]
    initial=record["initial"]
    for q,(a,_) in zip(initial,w.setup()[1:],strict=True):
        assert q["signature"]==digest(encode(a))
    for i,result in enumerate(data["out"]):
        assert len(result)==10 and 0<=result[5]<=6
        first,second=(b["out"][i] for b in initial)
        row=first[6]
        taught=first[4]==second[4]==1 and first[6]!=second[6] and (
               first[7]==g["a"][i] and second[7]==g["b"][i])
        goal=reference(g,k,p,i,row)
        exact=result[:6]==goal[:6] and result[7:]==goal[7:]
        held=result[5]==HOLD
        if held:
            assert not (result[0] or result[1] or result[3] or result[4])
            assert result[2]==-1 and result[7]==[-1]*14 and not result[8] and not any(result[9])
        if cut:
            assert not held
        values.append(dict(held=held,exact=exact,taught=taught,personal=result[0],write=result[4],
                           issues=bool(result[3] or result[2]>=0)))
    return {a:np.asarray([x[a] for x in values],float) for a in values[0]}


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    rows=[]
    forms=[]
    intervals=[]
    arms={}
    worlds={s:Fresh(s) for s in SALTS}
    expected_values={s:expected(w) for s,w in worlds.items()}
    fits={t:read(root/(t+"_fit.json")) for t in TAGS}
    for seed in "123":
        group=[v for t,v in fits.items() if t[2]==seed]
        for fam in "CG":
            assert fits[fam+"I"+seed]["initial"]==fits[fam+"P"+seed]["initial"]
        assert len({v["practice"] for v in group})==1
        pars=[v["parameters"] for v in group]
        assert max(pars)/min(pars)<1.01
    for tag in TAGS:
        doc=read(root/(tag+"_test.json"))
        fit=fits[tag]
        assert doc["tag"]==fit["tag"]==tag and doc["model"]==fit["model"]!=fit["initial"]
        assert (fit["seed"],fit["steps"],fit["batch"],fit["examples"])==(
                int(tag[-1]),UPDATES,BATCH,PRACTICE)
        assert sum(x["count"] for x in fit["curve"])==UPDATES
        for s,w in worlds.items():
            record=doc["trials"][str(s)]
            for key in ACTIONS:
                for pol in POLARITY:
                    kw=(w,expected_values[s],record,key,pol)
                    direct=compare(*kw)
                    cut=compare(*kw,cut=True)
                    values={**direct,**{"cut_"+k:v for k,v in cut.items()},
                         "loss":direct["held"]-cut["held"]}
                    unit={k:v.reshape(2,PAIRS).mean(0) for k,v in values.items()}
                    arms[tag,s,key,pol]=unit
                    mark=dict(model=tag[:2],seed=int(tag[-1]),salt=s,style=key+"_"+pol)
                    if pol=="deny":
                        floors=dict(held=90,loss=50)
                        ceilings={}
                    else:
                        floors=dict(exact=85 if pol=="allow" else 70)
                        ceilings=dict(held=2 if pol=="allow" else 10)
                    rows.append(stats(unit,mark,floors,ceilings,intervals))
                    for choice in range(8):
                        pick=np.array(w.phrase)==choice
                        forms.append(dict(**mark,form=choice,n=int(pick.sum()),
                                 **{k:int(sum(v[pick])) for k,v in values.items()}))
        print(tag,sum(q["passed"] for q in rows[-30:]),"out of 30",flush=True)
    differences=[]
    for tag in TAGS:
        if tag[1]!="I":
            continue
        for s in SALTS:
            for k in ACTIONS:
                for p in POLARITY:
                    a,b=[arms[tag[0]+t+tag[2],s,k,p] for t in "IP"]
                    pair={m:a[m]-b[m] for m in ("held","exact")}
                    meta=dict(model=tag[0],seed=int(tag[-1]),salt=s,style=k+"_"+p)
                    stats(pair,meta,{},{},differences)
    for file,records in (("per_panel",rows),("forms",forms),("intervals",intervals),
                         ("differences",differences)):
        write(root/(file+".csv"),records)


if __name__=="__main__":
    report()
