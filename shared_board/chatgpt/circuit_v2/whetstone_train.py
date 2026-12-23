"""Train additive output currents only, with an exact restart after two epochs."""
from pathlib import Path
import sys
from time import monotonic
import math
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import whetstone_collect as data
from whetstone_collect import cell,w

LR=.006
EPOCHS=8
SUB=512
ORDER=712331
MIX=639829


def load(folder,dev,mode):
    p=folder/("smoke.json"if mode=="tiny"else "collect.json")
    proof=w.read(p)["proof"]
    info=proof["config"]
    assert info["device"]==dev and info["code"]==data.files()
    assert info["picks"]==data.choices()
    cols=torch.tensor(proof["columns"],dtype=torch.long)
    buf={}
    expected=2 if mode=="tiny"else data.N
    assert len(proof["files"])==expected
    # Allocate once. Read a single small batch into host memory at a time.
    ofs=0
    for j in range(expected):
        tag="batch%03d"%j
        file=folder/(tag+".npz")
        assert w.digest(file)==proof["files"][tag]
        with np.load(file,allow_pickle=False)as rows:
            assert set(rows.files)=={"raw","base","sense","live","hold","y"}
            n=len(rows["y"])
            for k in rows.files:
                x=torch.from_numpy(rows[k])
                if k not in buf:
                    buf[k]=torch.empty((proof["count"],*x.shape[1:]),dtype=x.dtype,device=dev)
                assert len(x)==n and x.isfinite().all()
                buf[k][ofs:ofs+n].copy_(x)
            ofs+=n
    assert ofs==proof["count"] and buf["sense"].size(1)==len(cols)+1
    assert int(buf["sense"][:,-1].sum())==proof["turns"]
    return buf,cols,info,w.digest(p),proof["audit"]["initial"]


def shuffled(v,i):
    # Independent, bijective, no fixed points. All sampled positions contribute.
    n=len(v)
    g=torch.Generator(device="cpu").manual_seed(MIX+i)
    order=torch.randperm(n,generator=g)
    return order.roll(n//2).gather(0,order.argsort())


def train_epoch(arm,net,opt,buf,i,j,perm,dev):
    g=torch.Generator(device="cpu").manual_seed(ORDER+i*100+j)
    n=len(buf["y"])
    order=torch.randperm(n,generator=g).to(dev)
    losses=[]
    counts=[]
    trace=[]
    for k,idx in enumerate(order.split(SUB)):
        opt.zero_grad(set_to_none=True)
        v=buf["hold"][idx]if arm=="hold"else buf["live"][perm[idx]if arm=="mixed"else idx]
        value=net(buf["sense"][idx],v)
        scores=torch.cat((buf["raw"][idx]+value,buf["base"][idx]),1)
        error=F.cross_entropy(scores,buf["y"][idx])
        assert torch.isfinite(error)and value.abs().max()<=cell.LIMIT
        error.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if j==0 and k<2:
            grad=[float(p.weight.grad.norm())for p in (net.ear,net.what,net.speak)]
            assert grad[2]>0 and ((k==0 and max(grad[:2])==0)or(k==1 and min(grad[:2])>0))
            trace.append(grad)
        losses.append(float(error.detach()))
        counts.append(len(idx))
        opt.step()
    assert sum(counts)==n and len(losses)==math.ceil(n/SUB)
    return dict(epoch=j+1,n=n,loss=sum(a*b for a,b in zip(losses,counts))/n,
           values=losses,steps=len(losses),mass=w.flat(net),gradients=trace)


def native_bytes(net):
    return b"".join(p.detach().cpu().contiguous().numpy().astype("<f4",copy=False).tobytes()for p in net.parameters())


def identity(folder,i,dev,arm,mode):
    assert arm in cell.ARMS and mode in ("tiny","full")
    return folder/(mode+"_"+arm)


def save(target,payload):
    if not target.exists():
        with target.open("xb")as f:f.write(payload)
    assert target.read_bytes()==payload


def write(target,record):
    if target.exists():assert w.read(target)["proof"]==record["proof"]
    else:w.write(target,record)


def run(h,i,arm,dev,mode,how):
    t0=monotonic()
    data.check(h)
    assert how in ("pre","fit")
    folder=data.location(h,i,dev)
    site=identity(folder,i,dev,arm,mode)
    site.mkdir(exist_ok=True)
    buf,cols,info,seal,initial=load(folder,dev,mode)
    layer=cell.make(i,cols,dev)
    assert w.flat(layer)==initial
    perm=shuffled(buf["live"],i)
    size=perm.numel()
    assert torch.equal(torch.sort(perm).values,torch.arange(size)) and not (perm==torch.arange(size)).any()
    fingerprint=w.stamp(perm.tolist())
    perm=perm.to(dev)
    opt=torch.optim.Adam(layer.parameters(),lr=LR,foreach=False,fused=False)
    proof=dict(seed=i,arm=arm,device=dev,mode=mode,author=info["author"],collect=seal,source=w.digest(Path(__file__)),
        init=initial,epochs=EPOCHS,rate=LR,batch=SUB,order=ORDER,mix=MIX,permutation=fingerprint,params=layer.params)
    pre=site/"pre.json"
    saved=site/"two.pt"
    updates=[]
    start=monotonic()
    if how=="pre":
        for j in range(2):
            updates.append(train_epoch(arm,layer,opt,buf,i,j,perm,dev))
        data.free(h)
        if not saved.exists():
            with saved.open("xb")as f:
                torch.save(dict(weights=layer.state_dict(),optim=opt.state_dict(),proof=proof,updates=updates),f)
        else:
            earlier=torch.load(saved,map_location="cpu",weights_only=True)
            assert earlier["proof"]==proof and earlier["updates"]==updates
        witness=train_epoch(arm,layer,opt,buf,i,2,perm,dev)
        out=dict(spec=proof,updates=updates,checkpoint=w.digest(saved),witness=witness)
        write(pre,dict(proof=out,setup=start-t0,elapsed=monotonic()-start))
        print(how,i,arm,updates[-1]["loss"],round(monotonic()-start,2),flush=True)
        return
    baseline=w.read(pre)["proof"]
    assert baseline["spec"]==proof and baseline["checkpoint"]==w.digest(saved)
    obj=torch.load(saved,map_location="cpu",weights_only=True)
    assert obj["proof"]==proof and obj["updates"]==baseline["updates"]
    layer.load_state_dict(obj["weights"],strict=True)
    opt.load_state_dict(obj["optim"])
    assert w.flat(layer)==obj["updates"][-1]["mass"]
    for j in range(2,EPOCHS):
        z=train_epoch(arm,layer,opt,buf,i,j,perm,dev)
        if j==2:assert z==baseline["witness"]
        updates.append(z)
    save(site/"extra.f32",native_bytes(layer))
    assert w.digest(site/"extra.f32")==w.flat(layer)
    out=dict(spec=proof,updates=updates,pre=w.digest(pre),trained=w.flat(layer))
    write(site/"fit.json",dict(proof=out,setup=start-t0,elapsed=monotonic()-start))
    print(how,i,arm,updates[-1]["loss"],round(monotonic()-start,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
