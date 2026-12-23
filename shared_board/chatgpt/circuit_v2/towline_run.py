"""TOWLINE, CPU. Fit and replay from numeric state on a separate process."""
import sys
import json
from hashlib import sha256
from pathlib import Path
import os
import time
from shutil import disk_usage
import numpy as np
import torch
from torch.nn import functional as fn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towline_cell as cell
import towline_cases as c

BATCH=24
STEPS=360
LOCK="00bd8f4fe31419bcaa5ff25ab3a6ee94496da379354658f57e85de601972e55f"
ALPHA="7ebe06256f80f762073876a3850f7a6e10115462fe16edb0626440e23654e0f2"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,obj):
    if not p.exists():
        with p.open("x",encoding="utf-8")as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
    assert read(p)==obj
    return digest(p)


def config(i,info):
    assert info["held"]==LOCK and info["alphabet"]==ALPHA
    return dict(seed=i,trial=c.SEED+i,software=torch.__version__,batch=BATCH,
        steps=STEPS,rate=.02,clip=1,arcs=cell.DRAWS,contacts=len(info["vocab"]),
        sources={k:digest(Path(__file__).with_name(k+".py"))for k in (
        "towline_run","towline_cases","towline_cell","incharacter_lesson","incharacter_cases")},
        **{k:v for k,v in info.items()if k!="vocab"})


def make(i,arm,width):
    torch.manual_seed(c.SEED+i)
    net=cell.Through(width,arm=="pool")
    if arm=="gru":
        return cell.Plain(width,cell.count(net))
    return net


def stamp(net):
    return sha256(b"".join(t.detach().contiguous().numpy().tobytes()
        for t in net.parameters())).hexdigest()


def states(v):
    return sha256(v.detach().contiguous().numpy().tobytes()).hexdigest()


def prefix(net,x):
    z=x[:12]
    s=net.initial(len(z))
    for k,u in enumerate(z.unbind(1)):
        s=net.advance(s,u)
        assert torch.equal(net.hear(z[:,:k+1]),s)
    assert torch.equal(s,net.advance(s,torch.zeros_like(u)))
    assert torch.equal(net(z),net.read(s))
    assert torch.equal(net(z),net.read(s.clone()))


def fit(net,x,y):
    opt=torch.optim.Adam(net.parameters(),lr=.02)
    rows=[]
    t=time.perf_counter()
    for k in range(STEPS):
        j=k%(len(x)//BATCH)
        pos=slice(j*BATCH,(j+1)*BATCH)
        opt.zero_grad(set_to_none=True)
        out=net(x[pos])
        loss=fn.cross_entropy(out,y[pos])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (k+1)in (1,10,30,90,180,270,360):
            rows.append(dict(step=k+1,risk=float(loss.detach()),grad=float(norm),
                           matches=int((out.argmax(1)==y[pos]).sum()),signature=stamp(net)))
    return rows,time.perf_counter()-t


@torch.no_grad()
def exam(net,x):
    net.eval()
    prefix(net,x)
    result={}
    for start in range(0,len(x),72):
        # Entire quartets are kept together. Exchange only the links between
        # identical words with a reversed working item. The donor's answer
        # has no path to the receiver.
        v=x[start:start+72]
        s=net.hear(v)
        before=states(s)
        y=net.read(s)
        assert torch.equal(y,net.read(s.clone()))
        group={"ordinary":y}
        if isinstance(net,cell.Through):
            silent=s.clone()
            silent[:,1:]=0.
            moved=s.clone()
            moved[:,1:]=s[:,1:].reshape(-1,2,3,net.width,net.width).flip(1).reshape_as(s[:,1:])
            assert torch.equal(moved[:,:1],s[:,:1])
            group.update(erase=net.read(silent),single=net.read(s,True),exchange=net.read(moved))
            if net.pooled:
                assert torch.equal(group["erase"],y)
            assert torch.equal(group["exchange"].argmax(1),y.argmax(1).reshape(-1,2,3).flip(1).flatten())
        assert before==states(s)
        for label,z in group.items():
            assert torch.isfinite(z).all()
            entry=result.setdefault(label,dict(ids=[],state=[],logits=[]))
            entry["ids"].extend(z.argmax(1).tolist())
            entry["state"].append(before)
            entry["logits"].append(states(z))
    return result


def work(h,i,phase):
    assert i in (1,2,3)and phase in ("check","fit","replay")
    assert disk_usage(h).free>15*2**30
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    info,arrays=c.data(i)
    cfg=config(i,info)
    orig,other,y,x,test=[torch.from_numpy(v)for v in arrays]
    if phase=="check":
        assert test.shape==(1152,)and orig.shape==(2160,8,103)
        for a in c.ARMS:
            net=make(i,a,103)
            prefix(net,orig)
            print(i,a,cell.count(net),net.size,cfg["moved"])
        return
    root=h/("v2towline"+str(i))
    root.mkdir(exist_ok=True)
    sig=save(root/"settings.json",cfg)
    log={}
    for a in c.ARMS:
        net=make(i,a,103)
        f=root/(a+".npz")
        p=root/(a+".json")
        step=other if a=="mispaired" else orig
        prefix(net,step)
        if phase=="fit" and not p.is_file():
            init=stamp(net)
            trace,elapsed=fit(net,step,y)
            model=stamp(net)
            t=time.perf_counter()
            result=exam(net,x)
            cost=time.perf_counter()-t
            with f.open("xb")as fd:
                np.savez(fd,**{k:w.detach().numpy()for k,w in net.state_dict().items()})
            save(p,dict(settings=sig,initial=init,model=model,updates=trace,training=elapsed,exam=cost,
                        storage=net.size,parameters=cell.count(net),packet=digest(f),answers=result))
        d=read(p)
        assert sig==d["settings"] and digest(f)==d["packet"]
        if phase=="replay":
            with np.load(f,allow_pickle=False)as m:
                net.load_state_dict({k:torch.from_numpy(m[k])for k in m.files},strict=True)
            assert stamp(net)==d["model"]and exam(net,x)==d["answers"]
        log[a]=digest(p)
        print(i,phase,a,round(d["training"],2),d["model"][:10],flush=True)
    main=save(root/"result.json",log)
    if phase=="replay":
        save(root/"restart.json",dict(settings=sig,result=main))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for seed in sys.argv[3:]:
        work(h,int(seed),sys.argv[2])
