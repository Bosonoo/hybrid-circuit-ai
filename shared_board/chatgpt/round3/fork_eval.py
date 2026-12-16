"""R3FORK. Grade contact selection, ahead of any claim about action."""
import argparse
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fork_cell import Fork,TAGS,CODE,REPLACE,STAY
from fork_fit import UPDATES,BATCH,PRACTICE,checksum,store,OUT,HOME
from fork_world import (practice,QUESTIONS,SALTS,SETS,USUAL,GO,DRAW)
from mep_exam import load,flatten
from canvas_report import write


def trained(tag,dev="cpu"):
    m=Fork(tag[:3])
    m.load_state_dict(torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True))
    doc=load(OUT/CODE/(tag+"_fit.json"))
    assert checksum(m)==doc["model"]
    return m.eval().requires_grad_(False).to(dev)


@torch.inference_mode()
def take(tag,panels):
    m=trained(tag)
    recorded={}
    for (s,k),(data,_,_,proof) in panels.items():
        hidden=[]
        for batch in zip(*(x.split(128) for x in data[:3])):
            assert torch.equal(m.lookup(batch[0]),batch[2])
            hidden.append(m(*batch))
        logits=torch.cat(hidden)
        recorded[f"{s}_{k}"]=dict(proof=proof,pick=flatten(logits.argmax(1)))
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,model=checksum(m),panels=recorded))


def evaluate(result,world):
    data,y,_,proof=world
    assert result["proof"]==proof and result["pick"].startswith("x")
    pick=torch.tensor([int(x) for x in result["pick"][1:]])
    assert pick.shape==y.shape and pick.min()>=0 and pick.max()<5
    # Without a live candidate the attempted change has no effect.
    reply=torch.where(pick.eq(REPLACE)&~data.hit.any(-1),STAY,pick)
    ok=data.right[torch.arange(len(y)),pick]
    assert torch.equal(ok,reply.eq(y))
    panel=ok.numpy().reshape(QUESTIONS,4,2)
    chosen=reply.numpy().reshape(QUESTIONS,4,2)
    item={name:panel[:,j,0] for j,name in enumerate(USUAL)}
    item.update(keep=panel[:,0,1],quiet=panel[:,:,1].all(-1),
                any_move=np.isin(chosen[:,:,1],(GO,DRAW)).any(-1),
                joint=panel.all((1,2)),accuracy=panel.mean((1,2)),
                pair=panel.all(2).mean(1),harm=~panel[:,0,1])
    return item


def main():
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",action="store_true")
    args=cli.parse_args()
    parts={(s,k):practice(s,k,QUESTIONS) for s in SALTS for k in SETS[1:]}
    root=OUT/CODE
    if args.run:
        for name in TAGS:
            take(name,parts)
    fit={tag:load(root/(tag+"_fit.json")) for tag in TAGS}
    for seed in "123":
        one=[v for tag,v in fit.items() if tag[-1]==seed]
        assert len({(v["practice"],v["schedule"]) for v in one})==1
        assert all(len({v["initial"] for v in one if v["tag"][0]==k})==1 for k in "CG")
        sizes=[v["parameters"] for v in one]
        assert max(sizes)/min(sizes)<1.01
    rows,intervals,compare=[],[],[]
    records={}
    for tag,receipt in fit.items():
        tests=load(root/(tag+"_test.json"))
        assert tag==receipt["tag"]==tests["tag"] and tests["model"]==receipt["model"]!=receipt["initial"]
        assert receipt["steps"]==UPDATES and receipt["examples"]==8*PRACTICE and receipt["batch"]==BATCH
        assert sum(x["updates"] for x in receipt["curve"])==UPDATES
        for (s,k),v in parts.items():
            scores=evaluate(tests["panels"][f"{s}_{k}"],v)
            records[tag,s,k]=scores
            stamp=dict(model=tag[:3],seed=int(tag[3]),salt=s,style=k)
            trial=statistics(stamp,scores,intervals)
            low=dict(write=90,read=90,point=85,draw=85,quiet=90,keep=95,pair=85,joint=70)
            failures=[x for x in low if trial[x]<low[x]]
            if trial["any_move"]>5:
                failures.append("any_move")
            rows.append(dict(**trial,passed=int(not failures),failed="|".join(failures)))
        print(tag,sum(x["passed"] for x in rows[-6:]),"of 6")
    for a,b in (("IC","IF"),("PC","PF"),("IC","PC"),("IF","PF")):
        for f in "CG":
            for seed in "123":
                for s,k in parts:
                    left,right=records[f+a+seed,s,k],records[f+b+seed,s,k]
                    delta={x:left[x].astype(float)-right[x] for x in left}
                    data=dict(model=f,seed=int(seed),salt=s,style=k,first=a,second=b)
                    statistics(data,delta,compare)
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",intervals)
    write(root/"differences.csv",compare)


def statistics(meta,metrics,table):
    take=np.random.default_rng(meta["salt"]+601).multinomial(
        QUESTIONS,np.full(QUESTIONS,1./QUESTIONS),2000)
    trial=dict(meta)
    for name,values in metrics.items():
        trial[name]=100.*values.mean()
        a,b=np.percentile(100.*(take @ values)/QUESTIONS,[2.5,97.5])
        table.append(dict(**meta,quantity=name,score=trial[name],low=a,high=b))
    return trial


if __name__=="__main__":
    main()
