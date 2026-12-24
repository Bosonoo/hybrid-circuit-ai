"""FLYMAP. Only fixture runs without the separately supplied and verified contact files."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flymap_cell as wire
import flymap_cases as deck
import flyfold_run as fold
from flyfold_run import lib,old,seal

PRIOR=("local","islands","hybrid","slots","tied","gru49")


def site(h,i):
    assert i in (1,2,3)
    return h/("v2flymap"+str(i))


def codes():
    return {**fold.codes(),**{"map_"+n:seal(Path(__file__).with_name("flymap_"+n+".py").read_bytes())
                                for n in ("cell","cases","run")}}


def make(a,i,pair):
    m=fold.c.make("local",i)
    (u,v),stats=wire.controls(pair,i,a)
    m.out.copy_(torch.from_numpy(u))
    m.back.copy_(torch.from_numpy(v))
    assert all(torch.equal(k,l) for k,l in zip(m.parameters(),fold.c.make("local",i).parameters()))
    return m,stats


def fixture():
    assert wire.fixture()=="synthetic directed counts only"
    assert deck.check()==256
    false=np.random.default_rng(17227)
    pair=tuple(false.choice([0,0,0,0,1,2,4],size=s) for s in ((30,18),(18,30)))
    for i in range(1,4):
        x,y,e=old.c.training(i,37)
        ref=None
        for a in wire.MODES:
            m,stats=make(a,i,pair)
            rep,invoice=make(a,i,pair)
            assert stats==invoice and lib.digest(m)==lib.digest(rep)
            l,s=m.flow(x)
            if a=="measured":ref=l.detach()
            if a=="sham":assert torch.allclose(l,ref,rtol=1e-6,atol=4e-6)
            if a in ("switch","readdress","return"):assert not torch.equal(l,ref)
            assert torch.equal(l[7:],m.flow(x[7:],s[6])[0])
            other=x.clone()
            other[7:]=0.
            assert torch.equal(l[:7],m.flow(other)[0][:7])
            assert m.n==346 and s.shape[-1]==49
            torch.nn.functional.cross_entropy(l[e].flatten(0,1),y.flatten()).backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    print("FLYMAP synthetic only. 15 causal fixtures. 256 held suffixes.")


def parent(root,i,a):
    p=fold.site(root,i)/a
    v,w=[json.loads((p/(s+".json")).read_bytes())["proof"] for s in ("fit","repeat")]
    assert v==w and v["code"]==fold.codes() and (v["seed"],v["arm"])==(i,a)
    model=fold.c.make(a,i)
    assert lib.digest(model)==v["first"]
    trained=(p if a in fold.c.NEW else old.site(root,i,a))/"final.pt"
    assert v["weights"]==seal(trained.read_bytes())
    model.load_state_dict(torch.load(trained,map_location="cpu",weights_only=True))
    assert lib.digest(model)==v["last"]
    return model,v


def train(m,root,i,a,repeat,proof):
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
def evaluate(m,n):
    x,y,e=deck.panel(n)
    begin=time.monotonic()
    l,s=m.flow(x)
    elapsed=time.monotonic()-begin
    assert torch.isfinite(l).all()and torch.isfinite(s).all()
    last=l[e[-1]]
    top=last.topk(2,dim=-1).values
    return dict(trace=seal(l,s),input=seal(x),target=seal(y),ticks=len(x),
                low=float((top[:,0]-top[:,1]).min()),
                answers=fold.d.pulse.score(last),loss=float(torch.nn.functional.cross_entropy(last,y[-1]))),elapsed


def run(root,source,i,phase):
    assert phase in ("fit","repeat")and i in (1,2,3)
    pair,header=wire.load(source)
    assert deck.check()==256
    native=parent(root,i,"local")[1]
    controls=PRIOR+wire.ARMS+("sham",)
    again=phase=="repeat"
    order=list(reversed(controls))if again else controls
    for a in order:
        begin=time.monotonic()
        p=site(root,i)/a
        p.mkdir(exist_ok=True,parents=True)
        out=p/(phase+".json")
        log=[]
        prior=None
        if a in PRIOR:
            m,prior=parent(root,i,a)
            assert prior["course"]==native["course"]
            meta=[]
        else:m,meta=make(a,i,pair)
        proof=dict(seed=i,arm=a,code=codes(),header=header,stats=meta,course=native["course"],
                   first=lib.digest(m),width=m.width,n=m.n,version=str(torch.__version__))
        if out.exists():
            prev=json.loads(out.read_bytes())["proof"]
            assert all(prev[k]==v for k,v in proof.items())
            continue
        if a in wire.ARMS:m,log=train(m,root,i,a,again,proof)
        elif a=="sham":
            earlier=p.parent/"measured"
            base=json.loads((earlier/"fit.json").read_bytes())["proof"]
            assert all(base[k]==proof[k]for k in ("header","code","seed","course"))
            assert base["weights"]==seal((earlier/"final.pt").read_bytes())
            weights=torch.load(earlier/"final.pt",map_location="cpu",weights_only=True)
            with torch.no_grad():
                for k,v in m.named_parameters():v.copy_(weights[k])
            proof["donor"]=base["last"]
        else:proof["donor"]=prior["last"]
        proof["last"]=lib.digest(m)
        cadence=time.monotonic()-begin
        m.eval()
        times={}
        proof["panels"]={}
        for n in reversed(deck.PANELS) if again else deck.PANELS:
            proof["panels"][n],times[n]=evaluate(m,n)
            if prior and n=="transfer":
                assert all(proof["panels"][n][k]==prior["panels"][n][k] for k in ("trace","ticks","answers","loss"))
        if again:assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
        lib.save(out,dict(proof=proof,log=[]if again else log,seconds=time.monotonic()-begin,training=cadence,times=times))
        print("FLYMAP",i,a,phase,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["fixture"]:fixture()
    else:
        assert len(sys.argv)==5
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
