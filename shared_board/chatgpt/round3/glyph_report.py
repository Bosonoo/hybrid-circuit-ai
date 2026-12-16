"""R3GLYPH. Rebuild the published outcome checks without model files."""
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
from glyph_exam import (panel,package,N,SALTS,PANELS,PHASES,FIRST,LAST,CODE,TAGS,OUT,digest)
from glyph_fit import BATCH,UPDATES,PRACTICE

GATES=dict(identify=85,point=85,draw=85,order=80,changed=80,neighbour=80,retired=90,
           absent=90,new_view=90,one_missing=90,conflict=90,quiet=95,task=65,
           donor=75,cross_cost=50,erase_cost=50,blind_cost=50)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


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
        assert len({(r["practice"],r["parameters"]) for r in rows})==1
        for f in "CG":
            assert fitted[f+"U"+s]["initial"]==fitted[f+"A"+s]["initial"]
    return fitted


def reference(d):
    x=letters(d.spoken).view(2*N,len(PHASES),14,54)
    words=torch.where(x.sum(-1)>0,x.argmax(-1),-1).tolist()
    pictured=canvas(d.picture).flatten(-2)
    targets=[]
    for j in range(len(PHASES)):
        entries=[]
        for i in range(2*N):
            active=int((pictured[i,j]>0).any())
            silent=int(d.command[i,j]==SILENT)
            unknown=int(not silent and not d.spoken[i,j].any())
            entries.append((silent,unknown,int(d.point[i,j]),active,int(d.command[i,j]==TEACH),
                            words[i][j],torch.where(pictured[i,j]>0)[0].tolist()))
        targets.append(entries)
    return targets


def judge(raw,goals):
    assert len(raw)==len(goals)
    score=[]
    for pred,targets in zip(raw,goals,strict=True):
        assert len(pred)==len(targets)==2*N
        outcomes=[]
        for receipt,target in zip(pred,targets,strict=True):
            silent,missing,place,act,write,choice,slot,speech,motion=receipt
            assert all(a in (0,1) for a in (silent,missing,act,write))
            assert -1<=place<=8 and 0<=slot<6 and 0<=choice<6
            assert len(speech)==14 and all(-1<=a<54 for a in speech)
            assert motion==sorted(set(motion)) and all(0<=a<2304 for a in motion)
            expected=(silent,missing,place,act,write,speech,motion)
            outcomes.append(int(expected==target))
        score.append(outcomes)
    return np.asarray(score,dtype=float)


def paired(values):
    return values.reshape(-1,2,N).min(1)


def measures(entry,targets):
    a=entry["outcomes"]
    normal=a["normal"]
    values=judge(normal,targets)
    double=paired(values)
    out=dict(zip(PHASES,double,strict=True))
    out.update({"individual_"+k:v.reshape(2,N).mean(0) for k,v in zip(PHASES,values,strict=True)})
    for j,k in enumerate(PHASES):
        out["admit_"+k]=np.asarray([q[4] for q in normal[j]]).reshape(2,N).mean(0)
    out["order"]=double[8:10].min(0)
    out["task"]=double[FIRST:LAST].min(0)
    out["whole"]=double.min(0)
    out["individual_all"]=values.min(0).reshape(2,N).mean(0)
    quiet=[[int(v[2]<0 and not v[3] and not v[-1]) for v in normal[t]] for t in (3,4)]
    out["quiet"]=paired(np.array(quiet)).min(0)
    main=targets[FIRST:LAST]
    for trial in ("cross","erase","blind"):
        controls=judge(a[trial],targets[:LAST] if trial=="blind" else main)
        out[trial]=paired(controls[-(LAST-FIRST):]).min(0)
        out[trial+"_cost"]=out["task"]-out[trial]
    donor=judge(a["cross"],[t[N:]+t[:N] for t in main])
    out["donor"]=paired(donor).min(0)
    return out


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    fits=check_fits(root)
    expected={}
    for salt in SALTS:
        for style in PANELS:
            d=package(*panel(salt,style),dim=style=="dim")
            expected[f"{salt}_{style}"]=(digest(*d),reference(d))
    rows=[]
    ranges=[]
    effects=[]
    for tag in TAGS:
        record=read(root/(tag+"_test.json"))
        assert record["tag"]==tag and record["model"]==fits[tag]["model"]
        assert record["trials"].keys()==expected.keys()
        for key,(verify,targets) in expected.items():
            data=record["trials"][key]
            assert data["proof"]==verify
            salt,style=key.split("_")
            meta=dict(model=tag[:2],seed=int(tag[2]),salt=int(salt),style=style)
            gen=np.random.default_rng(int(salt)+7853)
            ix=gen.multinomial(N,np.full(N,1./N),size=2000)
            scores=measures(data,targets)
            pct={}
            for k,z in scores.items():
                pct[k]=100.*z.mean()
                lo,hi=np.percentile(100.*(ix @ z)/N,(2.5,97.5))
                ranges.append(dict(**meta,key=k,rate=pct[k],low=lo,high=hi))
            fail=[k for k,limit in GATES.items() if pct[k]<limit]
            rows.append(dict(**meta,**pct,passed=int(not fail),failed="|".join(fail)))
        print(tag,[(r["style"],round(r["task"],1),r["passed"]) for r in rows[-len(expected):]],flush=True)
    for k in ("task","whole","order","point","identify"):
        for style in PANELS:
            for f in "CG":
                vals={u:[r[k] for r in rows if r["style"]==style and r["model"]==f+u] for u in "UA"}
                effects.append(dict(model=f,style=style,metric=k,free=np.mean(vals["U"]),
                     coached=np.mean(vals["A"]),gain=np.mean(np.array(vals["A"])-np.array(vals["U"]))))
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",ranges)
    write(root/"effects.csv",effects)


if __name__=="__main__":
    report()
