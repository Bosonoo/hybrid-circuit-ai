"""R3SWITCH. Apply the same ridge fit to teacher, sampled and all-action feedback."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_cell import (CODE,ARMS,TAGS,RIDGE,factory,OUT,HOME,checksum,Switched)
from switch_world import collect,group,REPEATS
from mep_fit import store


def digits(y):
    return "x"+"".join(str(i) for i in y.flatten().tolist())


def assemble(model,d,results):
    # Fit directly on observed actions. Rows with the same structural
    # response are reduced to sufficient statistics. No template index or
    # operation is used in the design matrix or in action choice at test.
    x=d["questions"][0].tokens[:,0].long()
    n=d["n"]
    count,_,full=model.currents(x)
    assert (count==n).all()
    if n==2:
        assert torch.equal(full,model.currents(d["questions"][1].tokens[:,0].long())[2])
    # Different terminal names disappear from the modifier currents.
    features,index=torch.unique(full.double(),dim=0,return_inverse=True)
    assert len(features)==len(d["rows"])
    start=0 if n==1 else 3
    legal=3 if n==1 else 5
    correct=results.eq(d["target"][:,None,:]).all(-1)
    assert correct.shape==(len(x),legal)
    active=torch.arange(legal)[None]+start
    random=d["chosen"][:,None]==active
    responses={}
    for arm in ARMS[1:]:
        if arm.startswith("l"):
            # Only here is the direction or type of write provided.
            take=d["order"]<round(len(x)*int(arm[1:])/100)
            votes=(d["truth"][:,None]==active).float()
        elif arm=="one":
            take=torch.ones(len(x),dtype=torch.bool)
            votes=(correct&random).float()*legal
        else:
            take=torch.ones(len(x),dtype=torch.bool)
            votes=correct.float()
        keys=index[take]
        cnt=torch.bincount(keys,minlength=len(features)).double()
        tally=torch.zeros(len(features),legal,dtype=torch.double).index_add_(0,keys,votes[take].double())
        use=cnt>0
        means=tally[use]/cnt[use,None]
        rows=features[use].clone()
        if arm=="word":
            rows[:,4*(len(model.known)-1):]=0.
        # One equation per distinct input with its mean observed effect.
        w=rows.T @ torch.linalg.solve(rows @ rows.T+RIDGE*torch.eye(len(rows)),means)
        responses[arm]=(w.float(),int(take.sum()),int(use.sum()))
    return responses


def segment(d,results,check):
    return dict(practice=d["proof"],snapshots=check,actions=digits(results),target=digits(d["target"]),
                selected=digits(d["chosen"]),labels=digits(d["truth"]),shape=list(results.shape))


@torch.no_grad()
def train(tag,dev,studies):
    t0=time.time()
    net=factory(tag,dev)
    parent=checksum(net.control)
    fixed=checksum(net.body)
    spans=[]
    fits={}
    controller=Switched("all",factory(tag,"cpu").control)
    for d in studies:
        y,s=collect(net,d)
        spans.append(segment(d,y,s))
        results=assemble(controller,d,y)
        for arm,(weights,used,present) in results.items():
            fits.setdefault(arm,[]).append((weights,used,present))
    assert checksum(net.body)==fixed and checksum(net.control)==parent
    root=HOME/CODE
    root.mkdir(exist_ok=True,parents=True)
    table={}
    for arm,parts in fits.items():
        slope=torch.cat([p[0] for p in parts],-1)
        controller.slope.copy_(slope)
        sig=checksum(controller)
        torch.save(slope,root/(tag+"_"+arm+".pt"))
        table[arm]=dict(model=sig,events=[p[1] for p in parts],rows=[p[2] for p in parts],
                        contacts=slope.numel())
    record=dict(tag=tag,original=parent,body=fixed,fits=table,examples=spans,
                visits=REPEATS,started=int(t0),ended=int(time.time()))
    store(OUT/CODE/(tag+"_fit.json"),record)
    print(tag,round(time.time()-t0,2),flush=True)


def smoke(dev):
    # Engineering checks use a small practice-only draw. No test curves.
    with torch.no_grad():
        for family in "CG":
            name=family+"PE1"
            net=factory(name,dev)
            tap=Switched("all",factory(name,"cpu").control)
            parts=[]
            for n in (1,2):
                w=group(405071,n,dev,4)
                a,b=collect(net,w,24)
                assert len(b) and 0<=int(a.min())<=int(a.max())<=3
                assert a.shape[0]==len(w["target"])
                z=assemble(tap,w,a)
                parts.append(z["all"][0])
            tap.slope.copy_(torch.cat(parts,-1))
            assert torch.isfinite(tap.slope).all()
            print(family,"practice interventions, restoration and shape OK",tap.slope.shape)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=())
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    if args.smoke:
        smoke(args.device)
    for seed in "123":
        matching=[t for t in args.jobs if t.endswith(seed)]
        if matching:
            worlds=[group(int(seed),n,args.device) for n in (1,2)]
            for tag in matching:
                train(tag,args.device,worlds)
            del worlds
