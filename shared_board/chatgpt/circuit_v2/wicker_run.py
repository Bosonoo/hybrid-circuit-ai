"""WICKER. Isolated CPU training, response probes and counterfactual read checks."""
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys
from time import monotonic,sleep
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicker_cases as c
import wicker_cell as cell

STEPS=1024
LR=.003
MODES=("ordinary","sham","no_links","owner","usable")


def read(p):return json.loads(p.read_bytes())
def digest(p):return c.sha(p.read_bytes())
def values(t):return t.detach().contiguous().numpy().astype("<f4",copy=False).tobytes()
def mass(net):return c.sha(b"".join(values(t)for t in net.parameters()))


def capacity(h):
    end=monotonic()+1800
    while disk_usage(h).free<17*2**30:
        if monotonic()>end:raise RuntimeError("disk reserve")
        sleep(12)


def save(p,v):
    capacity(p.parent)
    if p.exists():
        assert read(p)["proof"]==v["proof"]
        return
    raw=json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    with p.open("xb")as f:f.write(raw)
    assert p.read_bytes()==raw


def weights(path,obj):
    if not path.exists():
        capacity(path.parent)
        with path.open("xb")as f:torch.save(obj,f)
    return digest(path)


def data(batches):
    vocab,series,info=c.prepare(batches)
    raw=torch.from_numpy(vocab)
    packet=[tuple(torch.from_numpy(z)for z in batch)for batch in series]
    return raw,packet,info


def inputs(raw,seq):
    ids,lengths,y=seq
    return raw[ids],lengths,y


def configure(i,net):
    return dict(seed=i,arm=net.arm,start=mass(net),params=cell.count(net),state=net.state_count(),
                teacher=3,version=str(torch.__version__),steps=STEPS,rate=LR,initial=cell.INIT+i,
                delay=cell.DELAY,fall=cell.FALL,course=c.SEED+i,
                scripts={n:digest(Path(__file__).with_name("wicker_"+n+".py"))for n in ("cases","cell","run")})


@torch.inference_mode()
def guard(net,batch):
    x,n,y=batch
    expected=net(x,n)
    streaming=net.stream(x,n)
    diff=float((streaming-expected).abs().max())
    assert torch.isfinite(expected).all() and diff<.001
    secret=y.clone()
    y.copy_(y.flip(0))
    assert torch.equal(expected,net(x,n))
    y.copy_(secret)
    assert n.min()>7
    # A prefix followed by silence must agree regardless of unseen suffix.
    cut=n//2
    twin=x.clone()
    step=torch.arange(x.size(1))[None,:]
    twin[step>=cut[:,None]]=0.25
    assert torch.equal(net(x,cut),net(twin,cut))
    assert torch.equal(net.stream(x,cut),net.stream(twin,cut))
    return dict(delta=diff,matched=int(torch.equal(streaming.reshape(-1,12).argmax(1),
                  expected.reshape(-1,12).argmax(1))),labels=1,blind=1)


def update(net,data,opt):
    x,n,y=data
    opt.zero_grad(set_to_none=True)
    logits=net(x,n).reshape(len(x),3,12)
    err=F.cross_entropy(logits.flatten(0,1),y.flatten())
    assert torch.isfinite(err)
    err.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    good=(logits.argmax(-1)==y).sum(0).tolist()
    return [float(err.detach()),float(norm),*good]


def train(h,i,phase,arms):
    t0=monotonic()
    raw,series,stats=data(c.deck(i))
    assert len(series)==STEPS
    print(i,phase,stats["sequences"],stats["contacts"],round(monotonic()-t0,2),flush=True)
    for arm in arms:
        capacity(h)
        net=cell.make(i,arm)
        settings=configure(i,net)
        witness=guard(net,inputs(raw,series[0]))
        assert witness["matched"]
        if phase=="check":
            print(i,arm,settings["params"],settings["state"],witness,flush=True)
            continue
        proof=dict(settings=settings,training=stats,guard=witness)
        path=h/f"v2wicker{i}"/arm
        path.mkdir(exist_ok=True,parents=True)
        opt=torch.optim.Adam(net.parameters(),lr=LR,foreach=False,fused=False)
        start=monotonic()
        before=phase=="pre"
        file=path/("point100.pt"if before else "model.pt")
        if not before:
            saved=path/"point100.pt"
            pre=read(path/"pre.json")["proof"]
            assert digest(saved)==pre["checkpoint"]
            assert all(pre[k]==v for k,v in proof.items())
            obj=torch.load(saved,map_location="cpu",weights_only=True)
            assert obj["setup"]==proof
            net.load_state_dict(obj["net"],strict=True)
            opt.load_state_dict(obj["optim"])
            assert mass(net)==pre["anchor"]
        trace=[]
        for j in range(0 if before else 100,110 if before else STEPS):
            trace.append(update(net,inputs(raw,series[j]),opt))
            if j==99:
                anchor=mass(net)
                ck=weights(file,dict(net=net.state_dict(),optim=opt.state_dict(),setup=dict(proof)))
                proof.update(anchor=anchor,checkpoint=ck)
            if j==109:
                current=mass(net)
                if not before:
                    assert trace[:10]==pre["trace"][100:] and current==pre["restart"]
                proof["restart"]=current
        if not before:
            proof.update(trained=mass(net),origin=digest(path/"pre.json"),weight=weights(file,net.state_dict()))
            assert proof["trained"]!=settings["start"]
        proof["trace"]=trace
        dt=monotonic()-start
        save(path/(phase+".json"),dict(proof=proof,elapsed=dt))
        print(i,arm,phase,trace[-1][0],trace[-1][2:],round(dt,2),flush=True)


def response(z):
    y=z.reshape(-1,3,12)
    vals,rank=y.topk(2,-1)
    assert torch.isfinite(z).all()
    return dict(answer=rank[:,:,0].tolist(),runner=rank[:,:,1].tolist(),
          margin=(vals[:,:,0]-vals[:,:,1]).tolist(),fingerprint=c.sha(values(z)))


@torch.inference_mode()
def choices(net,x,n):
    z=net(x,n)
    v=net.stream(x,n)
    delta=float((z-v).abs().max())
    assert delta<.001 and torch.equal(v.reshape(-1,12).argmax(1),z.reshape(-1,12).argmax(1))
    out={"ordinary":response(z)}
    if net.arm!="gru":
        m,q=net.signals(x,n)
        own=torch.arange(len(n))^8
        use=torch.arange(len(n))^4
        out["sham"]=response(net.read(m.clone(),q.clone()))
        out["no_links"]=response(net.read(m*0,q))
        out["owner"]=response(net.read(m[own],q))
        out["usable"]=response(net.read(m,q[use]))
        assert out["ordinary"]==out["sham"]
    return dict(reads=out,delta=delta)


def examine(h,i,phase,arms):
    panels={f:data(c.held(f))for f in c.TESTS}
    reverse=phase=="replay"
    order=lambda v:list(reversed(v))if reverse else v
    for arm in order(arms):
        start=monotonic()
        path=h/f"v2wicker{i}"/arm
        net=cell.make(i,arm)
        entry=read(path/"fit.json")["proof"]
        assert entry["settings"]==configure(i,net)
        assert digest(path/"model.pt")==entry["weight"]
        net.load_state_dict(torch.load(path/"model.pt",map_location="cpu",weights_only=True),strict=True)
        net.eval()
        assert mass(net)==entry["trained"]
        out=dict(model=mass(net),trained=digest(path/"fit.json"),held={},records={})
        for f in order(c.TESTS):
            raw,series,meta=panels[f]
            out["held"][f]=meta
            out["records"][f]={}
            for j in order(range(24)):
                x,n,_=inputs(raw,series[j])
                out["records"][f][str(j)]=choices(net,x,n)
        assert mass(net)==out["model"]
        if reverse:assert out==read(path/"exam.json")["proof"]
        dt=monotonic()-start
        save(path/(phase+".json"),dict(proof=out,elapsed=dt))
        print(i,arm,phase,len(out["records"]),round(dt,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path(sys.argv[1]).resolve()
    assert root==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    seed=int(sys.argv[2])
    phase=sys.argv[3]
    assert seed in (1,2,3)and phase in ("check","pre","fit","exam","replay")
    selected=sys.argv[4:]or list(c.ARMS)
    assert set(selected)<=set(c.ARMS)
    if phase in ("exam","replay"):examine(root,seed,phase,selected)
    else:train(root,seed,phase,selected)
