"""FLYBALANCE. Equal training exposure, paired tests and restart on separate processes."""
from pathlib import Path
import sys
import json
import time
import shutil
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybalance_cell as cell
import flybalance_cases as deck
import flymap_run as old
from flymap_run import wire,lib,fold,seal

BASE=("measured","sham",*wire.ARMS[1:],*old.PRIOR)
CONTROLS=BASE+cell.ARMS


def site(h,i):
    return old.site(h/"v2flybalance",i)


def scripts():
    return {**old.codes(),**{"balance_"+s:seal(Path(__file__).with_name("flybalance_"+s+".py").read_bytes())
                                for s in ("cases","cell","run")}}


def policy(pair,arm,i):
    (out,back),info=cell.examine(pair,i,arm)
    net=fold.c.make("local",i)
    base=fold.c.make("local",i)
    net.out.copy_(torch.from_numpy(out))
    net.back.copy_(torch.from_numpy(back))
    assert all(torch.equal(x,y)for x,y in zip(net.parameters(),base.parameters(),strict=True))
    assert net.n==346 and net.width==49
    return net,info


def read(path):
    return json.loads(path.read_bytes())


def stored(h,arm,i):
    folder=old.site(h,i)/arm
    fit,rep=(read(folder/(s+".json"))["proof"]for s in ("fit","repeat"))
    assert fit==rep and fit["code"]==old.codes()
    assert (fit["seed"],fit["arm"])==(i,arm)
    return fit


def receive(h,pair,arm,i):
    base=stored(h,arm,i)
    if arm in old.PRIOR:
        net,q=old.parent(h,i,arm)
        assert base["donor"]==q["last"]
    else:
        net,info=old.make(arm,i,pair)
        assert base["stats"]==info
        name="measured"if arm=="sham"else arm
        source=stored(h,name,i)
        path=old.site(h,i)/name/"final.pt"
        assert source["weights"]==seal(path.read_bytes())
        for k,v in net.named_parameters():
            assert not k in dict(net.named_buffers())
        params=torch.load(path,map_location="cpu",weights_only=True)
        with torch.no_grad():
            for k,v in net.named_parameters():v.copy_(params[k])
    assert lib.digest(net)==base["last"]
    return net,base


@torch.no_grad()
def test(net,n):
    x,y,ends=deck.panel(n)
    start=time.monotonic()
    out,internal=net.flow(x)
    elapsed=time.monotonic()-start
    assert torch.isfinite(out).all() and torch.isfinite(internal).all()
    last=out[ends[-1]]
    answers=fold.d.pulse.score(last)
    high=last.topk(2,dim=-1).values
    q=dict(trace=seal(out,internal),input=seal(x),goal=seal(y),answers=answers,ticks=len(x),
           minimum=float((high[:,0]-high[:,1]).min()),loss=float(torch.nn.functional.cross_entropy(last,y[-1])))
    return q,elapsed


def fixture():
    assert deck.audit()==256
    import numpy as np
    rng=np.random.default_rng(451931)
    pair=tuple(rng.choice([0,0,1,3,6,1,1,2],size=s).astype(np.int64)for s in ((30,18),(18,30)))
    for i in (1,2,3):
        x,y,ends=deck.m.c.training(i,71)
        for name in cell.ARMS:
            net,_=policy(pair,name,i)
            logits,state=net.flow(x)
            assert torch.equal(net.flow(x[8:],state[7])[0],logits[8:])
            other=x.clone()
            other[8:]=0
            assert torch.equal(logits[:8],net.flow(other)[0][:8])
            loss=torch.nn.functional.cross_entropy(logits[ends].flatten(0,1),y.flatten())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("FLYBALANCE 9 synthetic fixtures, 256 new suffixes")


def run(h,source,i,phase):
    pair,v=wire.load(source)
    header=json.loads(json.dumps(v))
    assert deck.audit()==256 and phase in ("fit","repeat") and i in (1,2,3)
    again=phase=="repeat"
    native=stored(h,"measured",i)
    assert native["header"]==header
    for arm in reversed(CONTROLS)if again else CONTROLS:
        assert shutil.disk_usage(h).free>17*2**30
        start=time.monotonic()
        d=site(h,i)/arm
        d.mkdir(parents=True,exist_ok=True)
        dest=d/(phase+".json")
        if dest.exists():
            record=read(dest)["proof"]
            assert (record["code"],record["arm"],record["seed"])==(scripts(),arm,i)
            if again:assert record==read(d/"fit.json")["proof"]
            continue
        proof=dict(seed=i,arm=arm,header=header,course=native["course"],version=str(torch.__version__),
                    code=scripts())
        log=[]
        if arm in cell.ARMS:
            net,stats=policy(pair,arm,i)
            proof.update(stats=stats,first=lib.digest(net))
            net,log=old.train(net,h/"v2flybalance",i,arm,again,proof)
        else:
            net,parent=receive(h,pair,arm,i)
            assert parent["course"]==native["course"]and parent["header"]==header
            proof.update(donor=parent["last"],stats=[],first=parent["first"])
        proof.update(last=lib.digest(net),width=net.width,n=net.n)
        net.eval()
        fit=time.monotonic()-start
        if arm in BASE:
            for k in old.deck.PANELS:
                assert old.evaluate(net,k)[0]==parent["panels"][k]
        proof["panels"]={}
        times={}
        for n in reversed(deck.PANELS)if again else deck.PANELS:
            proof["panels"][n],times[n]=test(net,n)
        if again:assert read(d/"fit.json")["proof"]==proof
        lib.save(dest,dict(proof=proof,seconds=time.monotonic()-start,training=fit,
                           times=times,log=[]if again else log))
        print("FLYBALANCE",i,arm,phase,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["fixture"]:fixture()
    else:
        for i in map(int,sys.argv[4:]):run(Path(sys.argv[1]),Path(sys.argv[2]),i,sys.argv[3])
