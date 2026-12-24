"""FLYSHUTTER. Which frame matters? Dataset changes belong to the examiner only."""
from pathlib import Path
import json,sys,time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyvault_run as parent
from flyvault_run import d,seal,lib
from flyonset_run import record

MODES=("constant","alternating","pauses","both","late","early","end","begin","low")
CUT=101


def site(h,i,a):
    assert i in (1,2,3)and a in parent.cell.FAMILIES
    return h/f"v2flyshutter{i}"/a


def code():
    return {**parent.code(),"shutter":seal(Path(__file__).read_bytes())}


def pulse(name):
    assert name in MODES
    shift=name not in ("constant","alternating")
    x,y,e=d.panel("farwaver"if shift else"farvary")
    x=x.clone()
    positive=(x[:,:,6:12]>0)
    present=positive.any(-1)
    # Each illuminated transaction has a blank on both sides.
    first=present&~present.roll(1,0)
    last=present&~present.roll(-1,0)
    assert first.long().sum(0).eq(96).all() and last.long().sum(0).eq(96).all()
    start=(first*torch.arange(len(x))[:,None]).cummax(0).values
    odd=(torch.arange(len(x))[:,None]-start).remainder(2).bool()&present
    weak={"constant":torch.zeros_like(odd),"alternating":odd,
          "pauses":torch.zeros_like(odd),"both":odd,"late":odd&last,
          "early":odd&~last,"end":last,"begin":first&~last,"low":present}[name]
    x[:,:,6:12]=positive.float()*torch.where(weak,.96,1.)[...,None]
    if name in ("constant","both"):
        assert torch.equal(x,d.panel("farvary"if name=="constant"else"farwaver")[0])
    return x,y,e


def load(h,i,a):
    root=parent.site(h,i,a,"store_pair")
    x,y=[json.loads((root/(s+".json")).read_bytes())["proof"]for s in ("fit","repeat")]
    assert x==y and x["code"]==parent.code() and (i,a,"store_pair")==tuple(x[k]for k in ("seed","arm","route"))
    path=root/"final.pt"
    assert x["weights"]==seal(path.read_bytes())
    model=parent.cell.Relay(i,a,"store_pair")
    assert lib.digest(model)==x["first"]
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    assert lib.digest(model)==x["last"]
    model.eval()
    return model,x,seal((root/"repeat.json").read_bytes())


@torch.no_grad()
def capture(m,target,name,again,base):
    x,y,e=pulse(name)
    idx=torch.arange(x.size(1))
    l,z=m.flow(x)
    assert z.isfinite().all()and l.isfinite().all()
    path=target/(name+".npy")
    if not again and not path.exists():
        with path.open("xb")as g:np.save(g,z[CUT-1].numpy(),allow_pickle=False)
    old=torch.from_numpy(np.load(path,allow_pickle=False))
    assert torch.equal(old,z[CUT-1])
    follow=m.flow(x[CUT:],old)
    assert torch.equal(follow[0],l[CUT:])and torch.equal(follow[1],z[CUT:])
    hist=z[e,idx]
    prediction=l[e,idx]
    # record uses gain only to count calls and seal the trace.
    rec=record(l,z,torch.ones_like(l[...,0]),y,e)
    raw=seal(l,z)
    if name in ("constant","both"):
        ref=base["observations"]["farvary"if name=="constant"else"farwaver"]
        assert raw==ref["trace"]and rec["history"]==ref["dynamics"]and rec["answers"]==ref["answers"]
    return dict(inputs=seal(x,y,e),states=seal(hist),current=seal(prediction),restart=seal(path.read_bytes()),
                suffix=seal(*follow),trace=raw,choices=rec["history"],never=rec["exact"],steps=len(x),
                loss=rec["loss"],answers=rec["answers"],marks=rec["marks"])


@torch.no_grad()
def run(h,i,a,s):
    assert s in ("check","exam","replay")
    if s=="check":
        b,y,due=pulse("both")
        for n in MODES:
            x,y2,e=pulse(n)
            assert torch.equal(y,y2)
            assert torch.equal(x[:,:,6:12].sum(-1)>0,x[:,:,13:15].sum(-1)>0)
            if n in ("both","late","early","end","begin","low","pauses"):
                assert torch.equal(e,due) and torch.equal(x>0,b>0)
        print("FLYSHUTTER terminal changes verified",flush=True)
        return
    t0=time.monotonic()
    m,original,digest=load(h,i,a)
    root=site(h,i,a)
    root.mkdir(exist_ok=True,parents=True)
    yes=s=="replay"
    proof=dict(seed=i,arm=a,parent=digest,model=original["last"],code=code(),cut=CUT,observed={})
    cost={}
    for n in reversed(MODES)if yes else MODES:
        t=time.monotonic()
        proof["observed"][n]=capture(m,root,n,yes,original)
        cost[n]=time.monotonic()-t
    out=root/(s+".json")
    if yes:assert json.loads((root/"exam.json").read_bytes())["proof"]==proof
    if out.is_file():assert json.loads(out.read_bytes())["proof"]==proof
    else:lib.save(out,dict(proof=proof,seconds=time.monotonic()-t0,runtime=cost))
    print("FLYSHUTTER",i,a,s,round(time.monotonic()-t0,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
