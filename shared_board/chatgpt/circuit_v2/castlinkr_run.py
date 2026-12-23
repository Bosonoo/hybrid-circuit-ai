"""Rehearse the same 32,768 supervised casts with varied wording."""
from pathlib import Path
from time import monotonic
import os
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlinkr_cases as decks
import castlink_run as before
from castlink_run import m,c,digest,read,save,capacity,mass,weights,update,choice,batches,verify


def folder(h,i,a):
    assert i in (1,2,3)and a in decks.ARMS
    return h/f"v2castlinkr{i}"/a


def config(i,net,data,a):
    cfg=before.setup(i,net,data)
    for module in ("castlinkr_cases","castlinkr_run"):
        cfg["sources"][module]=digest(Path(__file__).with_name(module+".py"))
    return dict(cfg,variant=a,examples=decks.exercise(i,decks.label(a)))


def packet(i,a,n):
    rows=decks.chunk(i,a,n)
    return (*m.inputs(rows),m.targets(rows))


def run(h,i,phase,arms):
    data=c.practice(i)
    decks.check(i)
    assert c.STEPS==2048
    for a in arms:
        if a=='again':continue
        capacity(h)
        start=monotonic()
        d=folder(h,i,a)
        net=m.model(i,decks.ARMS[a])
        plan=config(i,net,data,a)
        opt=torch.optim.Adam(net.parameters(),lr=c.RATE,foreach=False,fused=False)
        probe=verify(net,decks.chunk(i,a,1))
        if phase=="check":
            row=update(net,opt,packet(i,a,1))
            assert row[1]>0 and mass(net)!=plan["start"]
            print(i,a,plan["params"],plan["state"],probe,row,flush=True)
            continue
        d.mkdir(parents=True,exist_ok=True)
        proof=dict(plan=plan,probe=probe,trace=[])
        if phase=="fit":
            prior=read(d/"pre.json")["proof"]
            assert plan==prior["plan"]and probe==prior["probe"]
            assert digest(d/"step100.pt")==prior["checkpoint"]
            z=torch.load(d/"step100.pt",weights_only=True,map_location="cpu")
            assert z["plan"]==plan and z["step"]==100
            net.load_state_dict(z["net"])
            opt.load_state_dict(z["opt"])
            torch.set_rng_state(z["rng"])
            assert mass(net)==prior["anchor"]
            proof["origin"]=digest(d/"pre.json")
        for step in range(1 if phase=="pre"else 101,1+(110 if phase=="pre"else c.STEPS)):
            row=update(net,opt,packet(i,a,step))
            proof["trace"].append(row)
            if step==100:
                proof["anchor"]=mass(net)
                proof["checkpoint"]=weights(d/"step100.pt",dict(net=net.state_dict(),opt=opt.state_dict(),
                         plan=plan,step=step,rng=torch.get_rng_state()))
            if step==110:
                proof["restarted"]=mass(net)
                if phase=="fit":
                    assert prior["trace"][-10:]==proof["trace"][:10]
                    assert prior["restarted"]==proof["restarted"]
            if step%512==0:
                print("update",i,a,step,round(row[0],5),round(monotonic()-start,2),flush=True)
        if phase=="fit":
            proof["model"]=mass(net)
            proof["saved"]=weights(d/"model.pt",net.state_dict())
            proof["delay"]=[]if a=="gru"else net.delay.detach().softmax(0).tolist()
        elapsed=monotonic()-start
        save(d/(phase+".json"),dict(proof=proof,elapsed=elapsed))
        print("done",i,a,phase,round(elapsed,2),flush=True)


def choice(z):
    v,i=z.topk(2,dim=-1)
    return torch.where(v[:,:,0]-v[:,:,1]>1e-5,i[:,:,0],-1).tolist()


@torch.inference_mode()
def evaluate(h,i,phase,arms):
    data=c.practice(i)
    groups=decks.check(i)
    assert not set(t for t,p,q in data)&set(t for g in groups.values()for t,p,q in g)
    packets=list(batches(data))
    replay=phase=="replay"
    for a in arms[::-1]if replay else arms:
        capacity(h)
        start=monotonic()
        d=folder(h,i,a)
        d.mkdir(parents=True,exist_ok=True)
        net=m.model(i,decks.ARMS[a])
        src=before.folder(h,i,"both")if a=="again"else d
        fit=read(src/"fit.json")["proof"]
        plan=config(i,net,data,a)
        assert fit["plan"]==(plan if a!="again"else before.setup(i,net,data))
        assert fit["saved"]==digest(src/"model.pt")
        net.load_state_dict(torch.load(src/"model.pt",map_location="cpu",weights_only=True))
        assert mass(net)==fit["model"]
        net.eval()
        proof=dict(plan=plan,model=mass(net),source=digest(src/"fit.json"),seed=i,arm=a,panels={})
        # Average labelled queries only in the explicitly privileged diagnostic.
        qs=[]; ys=[]; train=[]
        for u,l,y in packets:
            pred,_,q=net(u,l)
            train.extend(choice(pred))
            qs.append(q)
            ys.append(y[:,1])
        proof["training"]=train
        proof["last"]=[]
        for n in range(1793,c.STEPS+1):
            x,length,_=packet(i,a,n)
            proof["last"].extend(choice(net(x,length)[0]))
        if a!="gru":
            q,t=torch.cat(qs),torch.cat(ys)
            refs=F.normalize(torch.stack([q[t==k].mean(0)for k in range(12)]),dim=-1)
            proof["prototypes"]=c.stamp(refs.tolist())
        order=tuple(groups)
        for p in order[::-1]if replay else order:
            rows=groups[p]
            tested=verify(net,rows)
            x,n=m.inputs(rows)
            fast=net(x,n)
            pred,bank,cue=net(x,n,True)
            assert choice(fast[0])==choice(pred)
            result=dict(ordinary=choice(pred))
            if a!="gru":
                idx=torch.arange(len(rows))
                z=net.resolve
                assert torch.equal(z(bank.clone(),cue.clone()),pred)
                result.update(sham=choice(z(bank.clone(),cue.clone())),
                    erased=choice(z(bank*0,cue)),owner=choice(z(bank[idx^1],cue)),
                    issue=choice(z(bank,cue[idx^2])),privileged=choice(z(bank,refs[m.targets(rows)[:,1]])))
            proof["panels"][p]=dict(check=tested,hash=c.stamp(rows),outputs=result,
                  raw=c.stamp(pred.tolist()),bank=c.stamp(bank.tolist()),cue=c.stamp(cue.tolist()))
        if a=="again":
            ref=read(src/"replay.json")["proof"]
            assert ref==read(src/"exam.json")["proof"]
            for p in c.PANELS:assert proof["panels"][p]==ref["panels"][p]
            assert train==ref["training"]==proof["last"]
        if replay:assert read(d/"exam.json")["proof"]==proof
        elapsed=monotonic()-start
        save(d/(phase+".json"),dict(proof=proof,elapsed=elapsed))
        print("verified",i,a,phase,round(elapsed,3),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    i,phase=int(sys.argv[2]),sys.argv[3]
    arms=tuple(sys.argv[4:])or tuple(decks.ARMS)
    assert i in (1,2,3)and set(arms)<=set(decks.ARMS)
    assert phase in ("check","pre","fit","exam","replay")
    (evaluate if phase in ("exam","replay")else run)(h,i,phase,arms)
