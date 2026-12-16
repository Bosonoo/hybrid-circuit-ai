"""R3GLYPHR. Check exact paired recalled choices before any native speech."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_words import letters,SILENT,TEACH
from glyph_cell import canvas
from glyph_report import read,write,judge,measures,paired,GATES
from choice_exam import (OUT,CODE,TAGS,SALTS,STYLES,PROBES,N,panel,decision,package,digest,BEGIN)
from choice_fit import UPDATES,BATCH,PRACTICE


def check_fits(root):
    fitted={}
    for tag in TAGS:
        meta=read(root/(tag+"_fit.json"))
        assert meta["seed"]==int(tag[-1]) and meta["tag"]==tag
        assert meta["batch"]==BATCH and meta["steps"]==UPDATES and meta["examples"]==PRACTICE
        assert sum(v["count"] for v in meta["curve"])==UPDATES and meta["initial"]!=meta["model"]
        fitted[tag]=meta
    for s in "123":
        rows=[v for k,v in fitted.items() if k[-1]==s]
        assert len({(r["practice"],r["steps"]) for r in rows})==1
        for f in "CG":
            assert fitted[f+"L"+s]["initial"]==fitted[f+"D"+s]["initial"]
        counts=[v["parameters"] for v in rows]
        assert max(counts)/min(counts)<1.01
    return fitted


def reference(d):
    x=letters(d.spoken).view(2*N,d.ids.size(1),14,54)
    words=torch.where(x.sum(-1)>0,x.argmax(-1),-1).tolist()
    pictured=canvas(d.picture).flatten(-2)
    targets=[]
    for j in range(d.ids.size(1)):
        entries=[]
        for i in range(2*N):
            active=int((pictured[i,j]>0).any())
            silent=int(d.command[i,j]==SILENT)
            unknown=int(not silent and not d.spoken[i,j].any())
            entries.append((silent,unknown,int(d.point[i,j]),active,int(d.command[i,j]==TEACH),
                            words[i][j],torch.where(pictured[i,j]>0)[0].tolist()))
        targets.append(entries)
    return targets


def alt_scores(doc,targets):
    base=judge(doc["prelude"],targets[:BEGIN])
    score=dict(teach=paired(base).min(0))
    labels=targets[BEGIN:]
    shifted=[t[N:]+t[:N] for t in labels]
    for which in ("normal","cut","exchange","erase"):
        a=doc["outcomes"][which]
        raw=judge(a,labels)
        both=paired(raw)
        one=raw.reshape(len(labels),2,N).mean(1)
        score[which]=both[:2].min(0)
        score[which+"_forward"]=both[0]
        score[which+"_reverse"]=both[1]
        score[which+"_missing"]=both[2]
        score[which+"_individual"]=one[:2].mean(0)
        score[which+"_cost"]=score["normal"]-score[which]
        if which=="exchange":
            score["donor"]=paired(judge(a,shifted))[:2].min(0)
    return score


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    fits=check_fits(root)
    regular={}
    special={}
    for salt in SALTS:
        for styles,source,target in ((STYLES,panel,regular),(PROBES,decision,special)):
            for style in styles:
                data=package(*source(salt,style))
                target[f"{salt}_{style}"]=(digest(*data),reference(data))
    rows=[]
    choose=[]
    intervals=[]
    raw={}
    for tag in TAGS:
        record=read(root/(tag+"_test.json"))
        assert record["tag"]==tag and record["model"]==fits[tag]["model"]
        for which,expected,eval_fn,output in (("trials",regular,measures,rows),
                                            ("choices",special,alt_scores,choose)):
            assert record[which].keys()==expected.keys()
            for key,(stamp,goals) in expected.items():
                v=record[which][key]
                assert v["proof"]==stamp
                salt,style=key.split("_")
                scores=eval_fn(v,goals)
                raw[(tag,salt,style)]=scores
                item=dict(model=tag[:2],seed=int(tag[-1]),salt=int(salt),style=style)
                gen=np.random.default_rng(187649+int(salt))
                sample=gen.multinomial(N,np.full(N,1./N),size=2000)
                rates={}
                for k,p in scores.items():
                    rate=float(p.mean()*100)
                    rates[k]=rate
                    low,high=np.percentile(sample @ p*100/N,[2.5,97.5])
                    intervals.append(dict(**item,key=k,rate=rate,low=low,high=high))
                gates=GATES if which=="trials" else dict(teach=90,normal=80,normal_missing=90,
                       cut_cost=50,exchange_cost=50,donor=80,erase_cost=50)
                errors=[k for k,b in gates.items() if rates[k]<b-1.e-7]
                output.append(dict(**item,**rates,failed="|".join(errors),passed=int(not errors)))
        print(tag,sum(r["passed"] for r in rows[-len(regular):]),
              sum(r["passed"] for r in choose[-len(special):]),flush=True)
    deltas=[]
    for tag in TAGS:
        if tag[1]!="L":
            continue
        for salt in SALTS:
            gen=np.random.default_rng(187649+salt)
            sample=gen.multinomial(N,np.full(N,1./N),size=2000)
            for style in (*STYLES,*PROBES):
                opts=("task","whole") if style in STYLES else ("normal","normal_individual")
                for key in opts:
                    diff=(raw[tag,str(salt),style][key]-raw[tag[0]+"D"+tag[2],str(salt),style][key])
                    x,y=np.percentile(sample @ diff*100/N,[2.5,97.5])
                    deltas.append(dict(model=tag[0],seed=int(tag[-1]),salt=salt,style=style,
                                       key=key,gain=100*diff.mean(),low=x,high=y))
    write(root/"per_panel.csv",rows)
    write(root/"choice.csv",choose)
    write(root/"intervals.csv",intervals)
    write(root/"differences.csv",deltas)


if __name__=="__main__":
    report()
