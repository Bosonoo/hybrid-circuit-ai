"""FLYTALE. Each scored model advances on words only. No real devices."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_run as r
from flytale_run import c,d,lib,seal
import flyshutter_run as history

MODES=("hard","cross","soft","ideal")
CUT=14   # Inside "traded bags but kept ...". Excludes the emitted contact.


def site(h,i,a):
    assert i in (1,2,3)and a in c.OWN
    return h/f"v2flytale{i}"/a


def fingerprint():
    return dict(reader=r.code(),relay=history.code(),exam=seal(Path(__file__).read_bytes()))


def labels(v):
    z=v.topk(2,dim=-1)
    return torch.where(z.values[...,0]-z.values[...,1]>1e-6,z.indices[...,0],-1)


def resume(path,reader,relay,x,z,w,h,logits,s,soft,again):
    # A real file, written on the exam and restored on replay. The saved
    # state has no history of words or gold outputs. Check future perturbation.
    state=torch.cat((h[CUT-1],s[CUT-1]),-1)
    if not again and not path.exists():
        with path.open("xb")as fp:np.save(fp,state.numpy(),allow_pickle=False)
    old=torch.from_numpy(np.load(path,allow_pickle=False))
    assert torch.equal(state,old)
    other=x.clone()
    other[CUT:]=0
    a,b=reader.flow(other)
    assert torch.equal(a[:CUT],z[:CUT]) and torch.equal(b[:CUT],h[:CUT])
    lo,st=relay.flow(c.contacts(a[:CUT],soft))
    assert torch.equal(st,s[:CUT])and torch.equal(labels(lo),labels(logits[:CUT]))
    # Independent word-by-word path through both parts after the cut.
    levels=[]
    states=[]
    for word in x[CUT:]:
        level,old=c.step(reader,relay,word,old,soft)
        levels.append(level)
        states.append(old)
    u,v=torch.stack(levels),torch.stack(states)
    gap=max((v-torch.cat([h,s],-1)[CUT:]).abs().max().item(),
            (u-logits[CUT:]).abs().max().item())
    assert torch.equal(labels(u),labels(logits[CUT:]))and gap<.0001,(path.name,gap)
    return dict(gap=gap,cut=CUT,initial=seal(state),file=seal(path.read_bytes()),
                later=seal(u,v),words=seal(x[CUT:]),seen=seal(w[:CUT]))


def block(obs,reader,relay,mode,at,again):
    # Generate hidden states in causal order within the reader, then the relay.
    # This is the triangular scan of step(), with no return to the parser.
    x,want,y,end,dots=obs
    soft=mode=="soft"
    if mode=="ideal":
        z=h=None
        w=visible=want
        sensed=seal(w)
    else:
        z,h=reader.flow(x)
        assert torch.isfinite(z).all()and torch.isfinite(h).all()
        w=c.contacts(z,soft)
        visible=c.contacts(z)
        sensed=seal(z,h)
    logits,s=relay.flow(w)
    assert s.isfinite().all() and logits.isfinite().all()
    idx=torch.arange(x.size(1))
    ans=labels(logits[end,idx])
    assert y.shape==ans.shape
    saved=None
    if at is not None and mode!="ideal":
        saved=resume(at,reader,relay,x,z,w,h,logits,s,soft,again)
    same=visible.eq(want).all(-1)
    tick=torch.arange(len(x))[:,None]
    first=torch.where(same,len(x),tick).amin(0)
    contacts=same[dots,idx]
    # Read the same six-way answer just before and after the held question.
    before=labels(logits[dots[-1],idx])
    correct=ans==y
    miss=torch.where(correct,len(y),torch.arange(len(y))[:,None]).amin(0)
    extra=((~same)&want[...,15].bool()).sum(0)
    exact=contacts[1:].long().sum(0)
    goodtype=(visible[dots[1:],idx,12:]==want[dots[1:],idx,12:]).all(-1).sum(0)
    goodpair=(visible[dots[1:],idx,6:12]==want[dots[1:],idx,6:12]).all(-1).sum(0)
    vals=torch.stack((y[-1],ans[-1],before,correct[0].long(),contacts[0].long(),exact,
                      goodtype,goodpair,extra,first,miss,correct.sum(0)),1)
    return dict(data=vals.tolist(),length=len(x),events=len(y)-1,
                seen=seal(x),judge=seal(want,y,end,dots),reader=sensed,levels=seal(w),
                states=seal(s),answers=seal(logits,ans,before),resume=saved)


@torch.no_grad()
def check(i):
    assert d.verify()
    view=next(d.blocks("contrast"))
    x=view[0]
    assert (x[CUT-1]==d.W["but"]).all() and (x[CUT]==d.W["kept"]).all()
    for arm,reader in c.OWN.items():
        m=c.Reader(i,reader)
        core=history.parent.cell.Relay(i,arm,"store_pair")
        z,h=m.flow(x)
        for soft in (True,False):
            l,s=core.flow(c.contacts(z,soft))
            state=None
            for j,v in enumerate(x.unbind()):
                u,state=c.step(m,core,v,state,soft)
                assert (u-l[j]).abs().max()<1e-5
                assert (state-torch.cat([h[j],s[j]],-1)).abs().max()<1e-5
                assert torch.equal(labels(u),labels(l[j]))
        orig=block(view,m,core,"hard",None,False)
        alt=block(tuple([x]+[torch.zeros_like(v)if j in (1,2)else v for j,v in enumerate(view)if j>0]),
                  m,core,"hard",None,False)
        assert all(orig[k]==alt[k]for k in ("reader","levels","states","answers"))
        print("untrained causal check",i,arm,m.n+core.n,6*m.width+core.width,flush=True)


@torch.no_grad()
def run(h,i,a,again):
    t=time.monotonic()
    root=site(h,i,a)
    root.mkdir(parents=True,exist_ok=True)
    base,p,ref=history.load(h,i,a)
    models={k:r.load(h,i,k)for k in c.READERS}
    path=root/"exam.json"
    assert path.exists()==again and not (root/"replay.json").exists()
    f=fingerprint()
    if again:
        prior=json.loads(path.read_bytes())["proof"]
        control=prior["views"]
    proofs={}
    for panel in (d.PANELS[::-1]if again else d.PANELS):
        rows={k:[]for k in MODES}
        for j,obs in enumerate(d.blocks(panel)):
            for m in (MODES[::-1]if again else MODES):
                name=c.OWN[a]
                if m=="cross":name="rc" if name=="gru"else"gru"
                at=root/(m+".npy")if j==0 and panel=="contrast"else None
                rows[m].append(block(obs,models[name][0],base,m,at,again))
        for m,v in rows.items():
            key=panel+"_"+m
            proofs[key]=v
            if again:assert control[key]==v,key
        print(i,a,panel,round(time.monotonic()-t,1),flush=True)
    assert lib.digest(base)==p["last"] and f==fingerprint()
    assert all(lib.digest(m)==p0["last"]for m,p0 in models.values())
    result=dict(seed=i,arm=a,code=f,readers={q:k[1]["last"]for q,k in models.items()},
                relay=p["last"],ref=ref,views=proofs)
    if again:assert result==prior
    lib.save(root/"replay.json" if again else path,dict(proof=result,seconds=time.monotonic()-t))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,i,k=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if k=="check":check(i)
    else:
        mode=sys.argv[4]
        assert mode in ("exam","replay")
        run(home,i,k,mode=="replay")
