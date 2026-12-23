"""CASTLINK. Four independently initialised groups per batch. No token replay at test."""
from pathlib import Path
from time import monotonic
import sys
import os
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlink_cell as m
from castlink_cell import c
from wicker_run import digest,read,save,capacity,values,mass,weights


def folder(h,i,a):
    assert i in (1,2,3)and a in c.MODES
    return h/f"v2castlink{i}"/a


def setup(i,net,lessons):
    files=("castlink_run","castlink_cell","castlink_cases","wicker_cases","wicker_run",
        "chapbook_cases","chapbook_fiction","chapbook_chat","headword_cases")
    return dict(seed=i,arm=net.kind,initial=c.SALT+i,steps=c.STEPS,lr=c.RATE,clip=1.,
        sources={name:digest(Path(__file__).with_name(name+".py"))for name in files},
        course=c.stamp(lessons),episodes=len(lessons),batch=16,epochs=8,
        start=mass(net),params=m.count(net),state=net.size,ear=c.WIDTH,version=str(torch.__version__))


def delta(left,right):
    return max(float((a-b).abs().max())for a,b in zip(left,right,strict=True))


@torch.inference_mode()
def verify(net,rows):
    x,n=m.inputs(rows)
    direct=net(x,n)
    step=net(x,n,True)
    err=delta(direct,step)
    u,l=m.inputs([(s,(p+1)%12,(d+7)%12)for s,p,d in rows])
    assert torch.equal(u,x)and torch.equal(l,n)and not delta(direct,net(u,l))
    # No influence from a later padding slot or a later change at a real word.
    width=int(n.min())//2
    assert width>3
    base=net(x[:,:width],n.clamp_max(width),True)
    altered=x.clone()
    altered[:,width:]=.4
    test=delta(base,net(altered,n.clamp_max(width)))
    valid=torch.arange(x.size(1))[None,:]<n[:,None]
    padded=x.clone()
    padded[~valid]=.6
    masked=delta(direct,net(padded,n))
    assert max(err,test,masked)<.001,(err,test,masked)
    return dict(serial=err,hidden=1,causal=test,pad=masked)


def batches(data):
    assert len(data)==4096
    for start in range(0,4096,16):
        group=data[start:start+16]
        yield (*m.inputs(group),m.targets(group))


def update(net,opt,batch):
    opt.zero_grad(set_to_none=True)
    x,n,y=batch
    z=net(x,n)[0]
    loss=F.cross_entropy(z.reshape(-1,m.N),y.flatten())
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    match=z.detach().argmax(-1).eq(y)
    opt.step()
    return [float(loss.detach()),float(norm),int(match[:,0].sum()),int(match[:,1].sum()),int(match.all(1).sum())]


def run(h,i,phase,arms):
    data=c.practice(i)
    packets=list(batches(data))
    assert c.STEPS==len(packets)*8
    for a in arms:
        capacity(h)
        start=monotonic()
        d=folder(h,i,a)
        net=m.model(i,a)
        plan=setup(i,net,data)
        opt=torch.optim.Adam(net.parameters(),lr=c.RATE,foreach=False,fused=False)
        probe=verify(net,data[:16])
        if phase=="check":
            row=update(net,opt,packets[0])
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
            row=update(net,opt,packets[(step-1)%len(packets)])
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
    groups=c.decks(i)
    assert not set(t for t,p,q in data)&set(t for g in groups.values()for t,p,q in g)
    packets=list(batches(data))
    replay=phase=="replay"
    for a in arms[::-1]if replay else arms:
        capacity(h)
        start=monotonic()
        d=folder(h,i,a)
        net=m.model(i,a)
        fit=read(d/"fit.json")["proof"]
        assert fit["plan"]==setup(i,net,data)and fit["saved"]==digest(d/"model.pt")
        net.load_state_dict(torch.load(d/"model.pt",map_location="cpu",weights_only=True))
        assert mass(net)==fit["model"]
        net.eval()
        proof=dict(model=mass(net),source=digest(d/"fit.json"),seed=i,arm=a,panels={})
        # Average labelled queries only in the explicitly privileged diagnostic.
        qs=[]; ys=[]; train=[]
        for u,l,y in packets:
            pred,_,q=net(u,l)
            train.extend(choice(pred))
            qs.append(q)
            ys.append(y[:,1])
        proof["training"]=train
        if a!="gru":
            q,t=torch.cat(qs),torch.cat(ys)
            refs=F.normalize(torch.stack([q[t==k].mean(0)for k in range(12)]),dim=-1)
            proof["prototypes"]=c.stamp(refs.tolist())
        for p in c.PANELS[::-1]if replay else c.PANELS:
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
    arms=tuple(sys.argv[4:])or c.MODES
    assert i in (1,2,3)and set(arms)<=set(c.MODES)
    assert phase in ("check","pre","fit","exam","replay")
    (evaluate if phase in ("exam","replay")else run)(h,i,phase,arms)
