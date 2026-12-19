"""Paired, frozen comparison with zero reused float32 priors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import band_school as band
import compare_school as school
from fit_axis import Axis,AxisRival
from fit_comparison import Comparison,Rival,CONFIG,ck,decode,fp,now,read


ORIGIN=23780189
KINDS=("compare","band","axis")
METHODS=("inherit","gru")


def pool(seed,blocked):
    x=school.previous(np.random.default_rng(ORIGIN+seed),120000)
    unavailable=set(blocked)
    select=[]
    for i,v in enumerate(school.SAMPLES):
        codes=school.target((v-x)@school.PROXY)
        for kind in range(3):
            left=20
            for j in np.flatnonzero(codes==kind):
                key=x[j].astype("<f4").tobytes()
                if key in unavailable:
                    continue
                select.append((i,kind,x[j]))
                unavailable.add(key)
                left-=1
                if left==0:
                    break
            assert left==0
    prior=np.stack([r[2] for r in select])
    assert len(select)==600 and len(unavailable)-len(blocked)==600
    new=set(map(bytes,prior.astype("<f4")))
    assert len(new)==600 and not new.intersection(blocked)
    offers=school.SAMPLES[[item[0] for item in select]]
    expected=[school.phrase(n,k) for n,k,_ in select]
    values=[np.eye(2)[np.zeros(600,dtype=int)],offers,prior,np.ones((600,1))]
    cast=[torch.from_numpy(v.copy()).float() for v in values]
    return cast,expected


def overlaps(old,earlier):
    seen={}
    for offers,history in old:
        for j,(col,name) in enumerate(zip(history,offers,strict=True)):
            seen.setdefault(bytes(col),[]).append((j%60//3%10,name))
    counts=[0,0,0]
    for i,(name,col) in enumerate(zip(earlier[1].numpy(),earlier[2].numpy(),strict=True)):
        matches=seen.get(bytes(col),[])
        counts[0]+=bool(matches)
        counts[1]+=any(v==i//3%10 for v,_ in matches)
        counts[2]+=any(np.array_equal(x,name) for _,x in matches)
    return counts


def build(seed):
    old=[m.batch(CONFIG["steps"],seed) for m in (school,band)]
    earlier,_=school.held(seed,"continuous")
    rows=[(a[1][:,20:].numpy().reshape(-1,3),a[2][:,20:].numpy().reshape(-1,3)) for a in old]
    union=np.concatenate([z[1] for z in rows])
    near,_,_,token,_=band.challenge(seed,union)
    blocked=set(map(bytes,union.astype("<f4")))
    for z in (earlier,near):
        blocked.update(map(bytes,z[2].numpy().astype("<f4")))
    inputs,targets=pool(seed,blocked)
    digest=hashlib.sha256()
    for z in inputs:
        digest.update(z.numpy().astype("<f4").tobytes())
    contamination={k:overlaps(v,earlier) for k,v in
                   (("compare",rows[:1]),("band",rows[1:]),("union",rows))}
    return inputs,targets,dict(token=digest.hexdigest(),near=token,excluded=len(blocked),
                               contamination=contamination,overlap=0)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path=ck.private(a.name)
    path.mkdir(exist_ok=False)
    settings=dict(seed=a.seed,origin=ORIGIN+a.seed,updates=0,device="cpu",os_input=False,usd=0.)
    ck.record(path/"settings.json",dict(**settings,at=now(),sources=ck.source()))
    x,targets,proof=build(a.seed)
    summary=[]
    for kind in KINDS:
        for mode in METHODS:
            tag=f"v2{kind}{mode}{a.seed}"
            key="comparison" if kind=="compare" else kind
            d=json.loads((ck.private(tag)/(key+".json")).read_bytes())
            assert d["seed"]==a.seed and d["method"]==mode
            if kind!="compare":
                assert proof["near"]==d["near"]["token"]
                assert d["near"]["prior_overlap"]==proof["contamination"]["union"][0]
            reference=d["checkpoint"]
            assert fp(reference)==d["sha256"]
            values=read(reference,"cpu")
            assert values["step"]==1000 and values["practice"]==d["practice"]
            if kind=="axis":
                net=AxisRival() if mode=="gru" else Axis()
            else:
                net=Rival() if mode=="gru" else Comparison()
            net.load_state_dict(values["state"],strict=True)
            history,_=school.held(a.seed,"continuous")
            answers=[r["issued"] for r in d["examples"] if r["group"]=="continuous"]
            assert decode(net,history,"keep")==answers
            said=decode(net,x,"keep")
            n=sum(v==w for v,w in zip(said,targets,strict=True))
            summary.append(dict(name=tag,kind=kind,method=mode,said=said,score=n,sha256=d["sha256"],
                                previous=d["scores"]["continuous"]["correct"]))
            print(tag,n)
    ck.record(path/"fresh.json",dict(**settings,**proof,prior=x[2].tolist(),offers=x[1].tolist(),
                                     targets=targets,results=summary))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    run(cli.parse_args())
