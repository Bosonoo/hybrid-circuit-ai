"""Compare learned openings with fixed current words and different histories."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint as ck
import quill_world as q
import release
import thread_world as w
from thread_test import identify
import trail_memory as z
from trainer import now


def histories():
    def complete(pair):
        return "Q: "+pair[0]+"\nA: "+pair[1]+"\n"
    dog=next(names[0] for role,k,names in w.held() if k==4 and role=="dog")
    return {"hello":complete(q.PREFIX),"name":complete(q.tell([dog],"dog")[0]),
            "cup":complete(q.ball("left")[0]),"start":""}


def cases():
    for i,role in enumerate(w.ROLES):
        held=next(subset[1] for key,k,subset in w.held() if key==role and k==4)
        for k in (0,1):
            first=q.tell([held],role,k)[0][0]
            revise=q.tell([held],role,k,True)[0][0]
            for action,x in (("real",first),("revise",revise),("imagine","Imagine m"+first[1:]),
                             ("suppose","Suppose m"+first[1:])):
                assert x.endswith(held+".")
                yield dict(role=role,index=i,form=k,action=action,prefix="Q: "+x[:-len(held)-1])


def summary(rows):
    answer={}
    for tag in histories():
        stats={}
        for k in ("real","revise","imagine","suppose"):
            part=[x for x in rows if x["prior"]==tag and x["action"]==k]
            assert len(part)==12
            stats[k]=dict(full=sum(x["full"] for x in part),quiet=sum(x["quiet"] for x in part),
                    intended_min=min(x["intended"] for x in part),
                    intended_max=max(x["intended"] for x in part),
                    intended_mean=sum(x["intended"] for x in part)/12)
        answer[tag]=stats
    swings=[]
    for c in cases():
        if c["action"]!="real":
            continue
        x=[r["intended"] for r in rows if r["prefix"]==c["prefix"]]
        assert len(x)==4
        swings.append(max(x)-min(x))
    return dict(conditions=answer,maximum=max(swings),minimum=min(swings),
        falsified=all(s["real"]["full"]>=11 for s in answer.values()) and max(swings)<=.1)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    t=time.perf_counter()
    release.legacy().cl.FAST["on"]=False
    dw=release.legacy().dw
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(at=now(),sources=ck.source(),checkpoints=a.checkpoints,
            os_input=False,device="cpu",usd=0.,updates=0))
    for index,path in enumerate(a.checkpoints,1):
        net,meta=identify(path)
        model=net.core
        assert model.seed==index and isinstance(model,z.TrailCore)
        out=[]
        for tag,previous in histories().items():
            for item in cases():
                x=torch.as_tensor(dw.encode(previous+item["prefix"]),dtype=torch.long)[None]
                start=model.initial(1).lkey[:,z.CUT:]
                trace=z.charge(start,x,model.code,model.per_line)
                raw=model.onset(trace[:,-1])[0]
                winner=int(raw.argmax())
                level=float(raw.max())
                out.append(dict(**item,prior=tag,intended=float(raw[item["index"]]),
                        top=level,winner=winner,full=winner==item["index"] and level>=.55,
                        quiet=level<=.45,raw=raw.tolist()))
        rec=summary(out)
        ck.record(folder/f"probe_{index}.json",dict(checkpoint=path,seed=index,
            sha256=meta["sha256"],rows=out,stats=rec,history=histories(),elapsed=time.perf_counter()-t))
        print(index,{k:(v["real"]["full"],v["revise"]["full"],v["imagine"]["quiet"]+
                    v["suppose"]["quiet"]) for k,v in rec["conditions"].items()},rec["maximum"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoints",nargs=3,required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
