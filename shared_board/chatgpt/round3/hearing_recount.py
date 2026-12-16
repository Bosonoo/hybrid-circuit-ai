"""R3HEAR. Independent recount of the owner's supplied diagnostic on public data.

No snapshots or privileged operation labels are needed for the archived
panel means. Ridge fitting is a *labelled probe*, never a task result.
"""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from overlap_rails import Resistant,render
from overlap_challenge import FORMS
from canvas_report import OUT,read,write

CODE="R3HEAR"
SETS=("practice","development","transfer","distinct")


def panel(k,file="per_panel"):
    with (OUT/k/(file+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def stimuli():
    archive=read(OUT/"R3XR"/"cue_overlap.json")
    lines=[]
    for k,grammar in enumerate(FORMS):
        shapes=[(role,fmt) for role,group in grammar.items() if role!="show" for fmt in group]
        assert [tuple(q[:2]) for q in archive[str(k)]["rows"]]==shapes
        assert len(shapes)==38
        lines.extend([(k,label,s) for label,s in shapes])
    data=[render(fmt.format("dax","wux")) for k,role,fmt in lines]
    tail,ids=[torch.from_numpy(np.stack(q)).long() for q in zip(*data)]
    return lines,tail,ids


def counts(control,ids):
    n,pair,regions=control.fields(ids)
    codes=(ids*control.digits).sum(-1)
    row=torch.searchsorted(control.known,codes)
    known=control.known[row]==codes
    one=torch.nn.functional.one_hot(row,len(control.known)).double()*known[:,:,None]
    x=regions.double() @ one[:,:,:-1]
    return n.numpy(),x.flatten(1).numpy()


def probe(lines,arity,x,penalty=1.):
    """Stratify by the recovered arity. Count ties as errors."""
    labels=np.array([q[1] for q in lines])
    split=np.array([q[0] for q in lines])
    results=[dict() for _ in range(4)]
    for n in (1,2):
        fit=(arity==n)&(split==0)
        a=x[fit].astype(np.float64)
        names=np.unique(labels[fit])
        b=(names[None]==labels[fit,None]).astype(np.float64)
        weights=a.T @ np.linalg.solve(a @ a.T+penalty*np.eye(len(a)),b)
        active=(a!=0).any(0)
        for i in np.where(arity==n)[0]:
            q=x[i].astype(np.float64)
            prediction=q @ weights
            best=np.flatnonzero(np.abs(prediction-prediction.max())<=1.e-9)
            label=str(names[best[0]]) if len(best)==1 else "tie"
            hit=np.equal(q,a)
            results[split[i]][i]=dict(correct=int(label==labels[i]),predicted=label,
                       match=int(hit.all(1).any()),seen=int(hit[:,active].all(1).any()))
    return results


def total(r,i):
    batch=list(r[i].values())
    n=len(batch)
    assert n==38
    fresh=[a["correct"] for a in batch if not a["seen"]]
    return (sum(a["correct"] for a in batch),sum(a["match"] for a in batch),
            n-len(fresh),sum(fresh),len(fresh))


def run():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    records=[]
    def add(origin,name,measure,v,n):
        records.append(dict(source=origin,condition=name,measure=measure,
                            value=round(float(v),6),count=n))
    control=Resistant("C").eval()
    lines,tail,ids=stimuli()
    n,x=counts(control,ids)
    assert n.tolist()==[fmt.count("{}") for k,label,fmt in lines]
    pair=[render(v+" the link from dax to wux.") for v in ("accept","reject")]
    xx=torch.from_numpy(np.stack([s[1] for s in pair])).long()
    slots,xp=counts(control,xx)
    matches=[torch.where(row)[0].tolist() for row in control.candidates(xx)]
    assert matches==[[4,6]]*2 and torch.equal(xx[:,[4,6]],xx[:1,[4,6]].expand(2,-1,-1))
    assert not torch.equal(xx[0],xx[1]) and slots.tolist()==[2]*2
    equal=np.array_equal(xp[0],xp[1]) and np.array_equal(pair[0][0],pair[1][0])
    add("constructed","accept vs reject","same structural inputs",equal,1)
    for i,name in enumerate(SETS[1:],1):
        for strength in (.1,.5,1.,2.,10.):
            t,m,s,v,k=total(probe(lines,n,x,strength),i)
            add("label probe",name,"all ridge="+format(strength,"g"),t,38)
            if strength==1.:
                add("overlap",name,"full count matches",m,38)
                add("overlap",name,"matches on training-active columns",s,38)
                add("label probe",name,"novel on training-active columns",v,k)
        t=total(probe(lines,n,x[:,3*x.shape[1]//4:]),i)[0]
        add("label probe",name,"global ridge=1",t,38)
    xr=panel("R3XR")
    for group in "CG":
        for i,name in enumerate(SETS):
            for depth in (1,4):
                data=[r for r in xr if r["family"]==group and int(r["depth"])==depth and int(r["fresh"])==i]
                what=f"{group} {name} depth {depth}"
                add("R3XR",what,"mean pair_point (%)",mean(float(r["pair_point"]) for r in data),len(data))
                add("R3XR",what,"panels passed",sum(int(r["passed"]) for r in data),len(data))
    old=panel("R3TRD")
    for i in (1,2):
        for seed in "123":
            for lab,code in zip(("raw","nouns","freeze","rate"),("000","100","010","001")):
                z=[float(r["individual"]) for r in old if r["seed"]==seed and r["family"]=="C"
                   and int(r["fresh"])==i and (r["hint"]+r["keep"]+r["full"])==code]
                add("R3TRD","C"+seed+" "+SETS[i],lab+" individual (%)",mean(z),len(z))
    errors=[r for r in panel("R3YR","errors") if r["model"]=="CY" and r["site"].endswith("_title")]
    for phrase,size in Counter(r["raw"] for r in errors).most_common():
        add("R3YR",phrase,"CY title logged errors",size,len(errors))
    ex=[r for r in errors if r["raw"]=="Tell me what I called them."]
    add("R3YR","Tell me…","rewritten as name is Them",sum(r["heard"].endswith("name is Them.") for r in ex),len(ex))
    row,=[r for r in panel("R3O") if (r["model"],r["seed"],r["salt"],r["style"])==("C","2","187987","closed")]
    for measure in ("start","finished","coverage1","stray1","success1"):
        add("R3O","C2 salt 187987 closed",measure+" (%)",row[measure],1)
    root=OUT/CODE
    root.mkdir(exist_ok=True,parents=True)
    assert len(records)==92
    write(root/"recount.csv",records)
    print(len(records),"recount rows")


if __name__=="__main__":
    run()
