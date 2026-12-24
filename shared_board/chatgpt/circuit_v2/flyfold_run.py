"""FLYFOLD. Matched training, numerical restart, old and new matched cases."""
from pathlib import Path
import time,sys,json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyfold_cases as d
import flyfold_cell as c
from flyswap_run import lib,seal
import flyswap_run as old

ALL=c.source.ARMS+c.NEW


def site(root,i):
    assert i in (1,2,3)
    return root/("v2flyfold"+str(i))


def codes():
    return {**d.pulse.code(),**{"fold_"+s:seal(Path(__file__).with_name("flyfold_"+s+".py").read_bytes())
                                 for s in ("cell","cases","run")}}


def lineage(root,i):
    parents={}
    for a in c.source.ARMS:
        b=old.site(root,i,a)
        left,right=[json.loads((b/(k+".json")).read_bytes())["proof"] for k in ("fit","replay")]
        assert left==right and left["scripts"]==old.codes() and (left["seed"],left["arm"])==(i,a)
        assert left["last"]==seal((b/"final.pt").read_bytes())
        parents[a]=left
    assert len({p["course"]for p in parents.values()})==1
    return parents


def smoke(root,i):
    parents=lineage(root,i)
    count=d.verify()
    x,y,ends=old.c.training(i,8)
    for a in c.NEW:
        net=c.make(a,i)
        other=c.make(a,i)
        assert lib.digest(net)==lib.digest(other)
        if a in ("islands","spaced"):
            baseline=c.make("local",i)
            assert all(torch.equal(v,w)for v,w in zip(net.parameters(),baseline.parameters()))
            for t in ("out","back"):
                u=getattr(net,t)
                assert torch.allclose(u.sum(1),torch.ones(u.shape[0]))
                if a=="spaced":assert torch.equal(u.flatten().sort().values,getattr(baseline,t).flatten().sort().values)
        if a in ("tied","hybrid"):
            src=c.make("slots"if a=="tied"else"local",i)
            assert torch.equal(net.p.front[0].weight,src.p.learn[0].weight)
        l,s=net.flow(x)
        b=x.clone()
        b[10:]=0.
        j,k=net.flow(b)
        assert torch.equal(l[:10],j[:10])and torch.equal(s[:10],k[:10])
        torch.nn.functional.cross_entropy(l[ends].flatten(0,1),y.flatten()).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert y.min()>=0 and y.max()<6
        assert torch.equal(net.flow(x[9:],s[8])[0],l[9:])
    print("FLYFOLD verified",i,len(parents),count,flush=True)


def train(root,i,a,repeat,proof):
    m=c.make(a,i)
    p=site(root,i)/a
    f=p/"final.pt"
    early=p/"early.pt"
    opt=torch.optim.Adam(m.parameters(),lr=.01,foreach=False)
    if repeat:
        mine=json.loads((p/"fit.json").read_bytes())
        z=mine["proof"]
        assert z["checkpoint"]==seal(early.read_bytes()) and z["weights"]==seal(f.read_bytes())
        v=torch.load(early,map_location="cpu",weights_only=True)
        assert v["begin"]==proof and v["log"]==mine["log"][:100]
        lib.install(m,opt,v)
        with torch.no_grad():
            recover=seal(*m.flow(v["obs"],v["state"]))
        assert recover==z["resume"]
        steps=mine["log"]
        for j in range(101,111):assert old.step(m,opt,i,j)==steps[j-1]
        m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    else:
        assert not early.exists() and not f.exists()
        steps=[]
        for j in range(1,513):
            steps.append(old.step(m,opt,i,j))
            if j==100:
                with torch.no_grad():
                    x,_,_=old.c.training(i,81479)
                    suffix=x[9:].clone()
                    state=m.flow(x[:9])[1][-1].clone()
                    recover=seal(*m.flow(suffix,state))
                with early.open("xb")as out:
                    torch.save(dict(obs=suffix,state=state,log=steps,begin=proof,**lib.state(m,opt)),out)
        with f.open("xb") as out:torch.save(m.state_dict(),out)
    assert lib.digest(m)==steps[-1]["end"]
    assert seal(bytes.fromhex("".join(q["data"] for q in steps)))==proof["course"]
    proof.update(resume=recover,checkpoint=seal(early.read_bytes()),weights=seal(f.read_bytes()))
    return m,steps


@torch.no_grad()
def evaluate(m,n,parent):
    x,y,e=d.panel(n)
    t=time.monotonic()
    l,s=m.flow(x)
    dt=time.monotonic()-t
    assert torch.isfinite(l).all() and s.isfinite().all()
    if parent and n in ("transfer","blank","six"):
        assert seal(l)==parent["trials"][n]["arms"]["normal"]["hash"]
        assert seal(s)==parent["trials"][n]["state"]
    last=l[e[-1]]
    top=last.topk(2,dim=-1).values
    answer=d.pulse.score(last)
    return dict(trace=seal(l,s),ticks=len(x),data=seal(x,y),answers=answer,
        low=float((top[:,0]-top[:,1]).min()),loss=float(torch.nn.functional.cross_entropy(last,y[-1]))),dt


def run(root,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("check","fit","repeat")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="check":return smoke(root,i)
    parents=lineage(root,i)
    again=phase=="repeat"
    for a in reversed(ALL)if again else ALL:
        dest=site(root,i)/a
        dest.mkdir(exist_ok=True,parents=True)
        file=dest/(phase+".json")
        own=a in c.NEW
        model=c.make(a,i)
        start=time.monotonic()
        proof=dict(seed=i,arm=a,n=model.n,width=model.width,code=codes(),first=lib.digest(model),
                   course=parents["local"]["course"],version=str(torch.__version__))
        if file.exists():
            ref=json.loads(file.read_bytes())["proof"]
            assert all(ref[k]==v for k,v in proof.items())
            continue
        if own:model,history=train(root,i,a,again,proof)
        else:
            v=parents[a]
            assert proof["first"]==v["first"]
            model.load_state_dict(torch.load(old.site(root,i,a)/"final.pt",map_location="cpu",weights_only=True))
            assert lib.digest(model)==v["endpoint"]
            proof.update(weights=v["last"],checkpoint=v["middle"],resume=v["resumed"])
            history=[]
        model.eval()
        trained=time.monotonic()-start
        proof.update(last=lib.digest(model),panels={})
        times={}
        for n in reversed(d.PANELS)if again else d.PANELS:
            proof["panels"][n],times[n]=evaluate(model,n,parents.get(a))
        if again:assert proof==json.loads((dest/"fit.json").read_bytes())["proof"]
        lib.save(file,dict(proof=proof,log=[] if again else history,times=times,
                           seconds=time.monotonic()-start,train=trained))
        print("FLYFOLD",i,a,phase,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
