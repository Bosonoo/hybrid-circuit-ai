"""FLYONSET. Freeze a single short-duration parent. Compare sensory traces only."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyonset_cases as panels
import flyonset_cell as cell
import flybeat_run as prior
from flybeat_run import lib,seal


def site(h,i,a):
    assert a in ("slots","tied")and i in (1,2,3)
    return h/f"v2flyonset{i}"/a


def scripts():
    return {**prior.code(),**{"adapt_"+s:seal(Path(__file__).with_name("flyonset_"+s+".py").read_bytes())
                                  for s in ("cell","cases","run")}}


def record(logits,state,gain,y,e):
    idx=torch.arange(e.size(1))
    l=logits[e,idx]
    top=l.topk(2,dim=-1)
    pred=torch.where(top.values[...,0]-top.values[...,1]>1.e-6,top.indices[...,0],-1)
    assert state.isfinite().all()and not(gain.gt(1)|gain.lt(0)).any()
    good=pred==y
    before=torch.cat((torch.ones_like(good[:1]),good[:-1]))
    first=before.long().cummin(0).values.bool() & ~good
    assert (first.sum(0)==(~good).any(0)).all()
    marks=torch.stack([q.sum(1)for q in (good,first,good & ~before,before & ~good)],1)
    return dict(answers="".join("abcdefx"[k]for k in pred[-1].tolist()),marks=marks.tolist(),
         steps=float(gain.cumsum(0)[e[-1],idx].sum()),traces=seal(state,logits,gain),history=seal(pred),
         exact=int(good.all(0).sum()),loss=float(torch.nn.functional.cross_entropy(l[-1],y[-1])))


def snapshot(target,states,net,x,n,a,rev):
    stamp=n+"_"+a
    cut=2 if n in panels.TINY else 6
    if n=="mixed":
        # First actual sustained exposure, after a previous exchange.
        cut=next(t for t in range(9,len(x)-1)if ((x[t]==x[t-1]).all(-1)&x[t,:,15].eq(0)).any())
    file=target/(stamp+".npy")
    active=states[cut-1].clone()
    if not rev and not file.exists():
        with file.open("xb")as out:np.save(out,active.numpy(),allow_pickle=False)
    restore=torch.from_numpy(np.load(file,allow_pickle=False))
    assert torch.equal(active,restore)
    later=cell.flow(net,x[cut:],a,restore)[1]
    assert torch.equal(later,states[cut:])
    return dict(cut=cut,identity=seal(restore,later),file=seal(file.read_bytes()))


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("check","exam","replay")
    rev=stage=="replay"
    check=stage=="check"
    t0=time.monotonic()
    m,v,path=prior.load(h,i,a,"match")
    root=site(h,i,a)
    if not check:root.mkdir(parents=True,exist_ok=True)
    proof=dict(seed=i,arm=a,code=scripts(),parent=seal((path/"repeat.json").read_bytes()),
               model=v["last"],n=m.n,panels={},states={},live=25)
    assert torch.equal(panels.short("merged")[0],panels.short("single")[0])
    times={}
    for n in reversed(panels.NAMES)if rev else panels.NAMES:
        x,y,idx=panels.get(n)
        base=m.flow(x)
        data=dict(source=seal(x,y,idx),times=len(x),total=int((idx[-1]+1).sum()),values={})
        proof["panels"][n]=data
        if check and n not in ("mixed","single","transfer","short","noise"):continue
        for mode in reversed(cell.ARMS)if rev else cell.ARMS:
            b=time.monotonic()
            l,z,g=cell.flow(m,x,mode)
            times[n+"_"+mode]=time.monotonic()-b
            if mode=="steady":
                assert torch.equal(l,base[0])and torch.equal(z[...,:7],base[1])
                if n in ("transfer","six"):
                    assert seal(l,z[...,:7].contiguous())==v["observations"][n]["trace"]
            if check:
                x2=x.clone()
                x2[7:]=0.
                trial=cell.flow(m,x2[:10],mode)
                assert torch.equal(z[:7],trial[1][:7])
                assert torch.equal(cell.flow(m,x[6:],mode,z[5])[1],z[6:])
            elif n in ("mixed","single"):
                proof["states"][n+"_"+mode]=snapshot(root,z,m,x,n,mode,rev)
            data["values"][mode]=record(l,z,g,y,idx)
        if n in ("merged","single")and not check:
            for mode in cell.ARMS:
                assert len(data["values"][mode]["answers"])==180
    if check:
        print("FLYONSET",i,a,"timing, parent, step, censor and causality verified",flush=True)
        return
    for mode in cell.ARMS:
        a0,b0=[proof["panels"][n]["values"][mode]for n in ("single","merged")]
        assert a0["traces"]==b0["traces"]and a0["answers"]==b0["answers"]
    out=root/(stage+".json")
    if rev:assert json.loads((root/"exam.json").read_bytes())["proof"]==proof
    if out.is_file():assert json.loads(out.read_bytes())["proof"]==proof
    else:lib.save(out,dict(proof=proof,seconds=time.monotonic()-t0,times=times))
    print("FLYONSET",i,a,stage,round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
