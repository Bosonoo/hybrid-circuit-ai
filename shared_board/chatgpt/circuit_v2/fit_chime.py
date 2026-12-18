"""Compare information retained before the last linear connection on matched clocks."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import beat_world as b
import checkpoint as ck
import chime as c
import chime_world as w
import fit_beat as previous
from trainer import now
from visit_full import fp,read,write


def banks(seed):
    results={}
    references={}
    for arm in c.ARMS:
        learned=None
        if arm in c.TRAINED:
            name=arm.removeprefix("learn_")
            parent=f"v2beatvary{name}{seed}"
            prior=json.loads((ck.private(parent)/"beat.json").read_bytes())
            assert prior["seed"]==seed and prior["arm"]==name and prior["mixed"]
            assert prior["steps"]==b.STEPS and not prior.get("impulse",False)
            assert prior["sha256"]==fp(prior["checkpoint"])
            learned,_,payload=previous.resume(prior["checkpoint"])
            assert previous.params(learned)==prior["digest"]
            assert prior["practice_proof"]==previous.signature([s["stimulus"] for s in payload["history"]])
            references[arm]={k:prior[k] for k in ("seed","checkpoint","sha256","practice_proof","seconds","parameters")}
        net=c.Bank(arm,seed,learned).eval().requires_grad_(False)
        assert net.readout.numel()==150
        results[arm]=net
    return results,references


def fit(suite,origin,seed,baseline=None):
    from chime_boundary import Boundary,pair_index
    if baseline:
        base=json.loads((ck.private(baseline)/"chime.json").read_bytes())
        assert base["seed"]==seed and not base.get("boundary")
        assert base["sha256"]==fp(base["checkpoint"])
        frozen=read(base["checkpoint"],"cpu")["snapshot"]
        contact={k:Boundary() for k in c.ARMS}
    seconds={k:0. for k in c.ARMS}
    training=[]
    stats={k:c.Statistics() for k in c.ARMS}
    for i in range(1,b.STEPS+1):
        data=b.practice(seed,i,True)
        training.append(b.digest(data))
        if baseline:
            chosen=pair_index(data)
        for arm,net in suite.items():
            t=time.perf_counter()
            x,_=net.channels(data.x)
            stats[arm].observe(x,data.y,data.mask)
            if baseline:
                contact[arm].add(x,chosen)
            seconds[arm]+=time.perf_counter()-t
            if i==1 and arm in c.TRAINED:
                out,_=net.trained(data.x)
                assert torch.equal(out,net.trained.read(x))
        if i%100==0:
            print(i,"mixed batches",flush=True)
    proof=previous.signature(training)
    assert all(v["practice_proof"]==proof for v in origin.values())
    details={}
    for arm,net in suite.items():
        t=time.perf_counter()
        stats0=stats[arm]
        net.readout.copy_(stats0.solve())
        if baseline:
            original=frozen[arm]["model"]
            assert ck.differences(original,net.state_dict())==0.
            tuned,report=contact[arm].solve(stats0,net.readout)
            net.readout.copy_(tuned)
        seconds[arm]+=time.perf_counter()-t
        learned=arm in c.TRAINED
        details[arm]=dict(seconds=seconds[arm],saturated=stats0.saturated,coefficients=150,
              fixed=0 if learned else net.rate.numel()+net.projection.numel(),
              earlier_trainable=origin[arm]["parameters"]-150 if learned else 0,
              states=int(net.readout.shape[0]-1),n=stats0.gram[:,-1,-1].tolist(),
              peak_readout=float(net.readout.abs().max()))
        if baseline:
            details[arm]["boundary"]=report
    return details,training


def verify(folder,origin,suite,seed):
    meta=json.loads((ck.private(origin)/"chime.json").read_bytes())
    assert meta["seed"]==seed and meta["sha256"]==fp(meta["checkpoint"])
    saved=read(meta["checkpoint"],"cpu")
    deck=w.deck("extended","jitter8")
    assert saved["world"]==b.digest(deck)
    replay=[]
    for name,net in suite.items():
        checkpoint=saved["snapshot"][name]
        net.load_state_dict(checkpoint["model"],strict=True)
        current=checkpoint["state"]
        errors=[]
        exact=True
        for j,reference in enumerate(checkpoint["expected"]):
            point=checkpoint["start"]+j
            out,current=net(deck.x[:,point:point+1],current)
            error=ck.differences((out,current),reference)
            errors.append(error)
            exact&=torch.equal(out[:,0,1:3]<=0.,reference[0][:,0,1:3]<=0.)
        assert len(errors)==10
        replay.append(dict(method=name,delta=max(errors),decisions=exact,ticks=len(errors),
               continuations=len(deck.x),success=exact and max(errors)==0.))
    ck.record(folder/"replay.json",dict(parent=origin,seed=seed,sha256=meta["sha256"],replay=replay))
    assert all(z["success"] for z in replay)
    print(seed,"ten ticks, 72 histories, 9 arms verified",flush=True)


def evaluate(suite,folder):
    panels=[]
    cut={}
    for group in w.GROUPS:
        for schedule in b.SCHEDULES:
            deck=w.deck(group,schedule)
            runs=[]
            proof=b.digest(deck)
            for arm,net in suite.items():
                t=time.perf_counter()
                out,finish=net(deck.x)
                elapsed=time.perf_counter()-t
                rows=b.analyse(out,deck)
                scores=w.counts(rows)
                runs.append(dict(arm=arm,scores=scores,rows=rows,seconds=elapsed))
                panels.append(dict(group=group,clock=schedule,arm=arm,world=proof,**scores))
                if group=="extended" and schedule=="jitter8":
                    # Cut after the first request but before all the deadlines.
                    k=deck.x.size(1)//3
                    first,mid=net(deck.x[:,:k])
                    last,z=net(deck.x[:,k:],mid.clone())
                    gap=ck.differences((torch.cat((first,last),1),z),(out,finish))
                    assert gap<=1.e-6 and b.analyse(torch.cat((first,last),1),deck)==rows
                    nxt=mid.clone()
                    wanted=[]
                    for j in range(k,k+10):
                        y,nxt=net(deck.x[:,j:j+1],nxt)
                        wanted.append((y,nxt))
                    cut[arm]=dict(model=net.state_dict(),start=k,state=mid,expected=wanted,gap=gap)
                    frozen=proof
            ck.record(folder/f"trials_{group}_{schedule}.json",dict(group=group,clock=schedule,world=proof,
                      n=deck.x.size(0),ticks=deck.x.size(1),runs=runs))
    return panels,dict(world=frozen,snapshot=cut)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=time.perf_counter()
    seed=a.seed
    folder=ck.private(a.name)
    suite,ref=banks(seed)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,width=c.WIDTH,arms=c.ARMS,origins=ref,practice=b.PRACTICE,held=b.HELD,
              extended=w.EXTEND,jitter=w.JITTER,groups=w.GROUPS,schedules=b.SCHEDULES,rate=c.RATE,
              charge=c.CHARGE,ridge=c.RIDGE,device="cpu",usd=0.,os_input=False,
              previous=a.previous,n=b.COUNT,batches=b.STEPS,ticks=b.LENGTH,steps=0)
    if a.compare:
        assert not a.previous
        meta.update(boundary=True,compare=a.compare)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    if a.previous:
        return verify(folder,a.previous,suite,seed)
    details,history=fit(suite,ref,seed,a.compare)
    ck.record(folder/"fitted.json",dict(arms=details,history=history,proof=previous.signature(history)))
    summary,cut=evaluate(suite,folder)
    if a.compare:
        earlier=json.loads((ck.private(a.compare)/"chime.json").read_bytes())
        for left,right in zip(summary,earlier["panels"],strict=True):
            assert all(left[k]==right[k] for k in ("group","clock","arm","world","familiar","long","add",
                       "count","distance","short","beyond","mae"))
    pt=write(folder,"sensors",cut)
    ck.record(folder/"chime.json",dict(**meta,panels=summary,sha256=fp(pt),
              checkpoint=pt,seconds=time.perf_counter()-begin))
    for arm in suite:
        measured=[v for v in summary if v["group"]=="normal" and v["arm"]==arm]
        print(arm,"both, order, count, sum, travel",*[sum(z[k] for z in measured)
                 for k in ("both","ordered","count","add","distance")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--previous")
    p.add_argument("--compare")
    run(p.parse_args())
