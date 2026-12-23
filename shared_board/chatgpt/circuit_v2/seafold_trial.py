"""SEAFOLD. Train a portable writer, verify each replay from a fresh process."""
from pathlib import Path
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
import hashlib
import time
import math
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w


def proof(layer,opt,state):
    h=hashlib.sha256()
    def account(x):
        h.update(x.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    for p in layer.parameters():
        account(p)
        for _,v in sorted(opt.state[p].items()):
            account(v)
    for part in state:
        for t in part:
            account(t)
    return h.hexdigest()


def detach(s):
    return tuple(tuple(z.detach()for z in part)for part in s)


def step(net,layer,opt,x,y,state,k):
    # Exact cost schedule and supervised positions of INCHARACTER.
    opt.param_groups[0]["lr"]=.0003*min(1.,k/24)*(
        .1+.9*.5*(1+math.cos(math.pi*max(0.,(k-24)/(w.STEPS-24)))))
    opt.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        out,tail=net(x,state)
    hit=y.ne(-100)
    per=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    risk=(per.view_as(y).sum(1)/hit.sum(1).clamp_min(1)).mean()
    risk.backward()
    norm=torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
    prediction=out.detach().argmax(-1)
    exact=int((prediction.eq(y)|~hit).all(1).sum())
    raw=prediction.masked_fill(~hit,0).cpu().to(torch.int16).numpy().tobytes()
    if k in (1,2,11,60,61,70,w.STEPS):
        for m in layer.children():
            assert any(p.grad is not None and p.grad.abs().max()>0 for p in m.parameters())
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    opt.step()
    return detach(tail),dict(step=k,loss=float(risk.detach()),norm=float(norm),
                             exact=exact,words=hashlib.sha256(raw).hexdigest())


def restore(p,mode,layer,opt,device):
    a=w.read(p/"pre.json")
    assert a["method"]==mode and a["checkpoint"]==w.digest(p/"saved.pt")
    # A local checkpoint from the same run. No pickle is shipped to a client.
    d=torch.load(p/"saved.pt",map_location="cpu",weights_only=True)
    assert d["method"]==mode and d["at"]==mode["split"]
    layer.load_state_dict(d["model"])
    opt.load_state_dict(d["opt"])
    torch.random.set_rng_state(d["random"])
    if device=="cuda":
        torch.cuda.set_rng_state(d["cuda"])
    state=tuple(tuple(v.to(device)for v in part) for part in d["live"])
    assert proof(layer,opt,state)==a["anchor"]
    return state,a


def run(root,device,v,phase,kind):
    assert phase in ("pre","fit") and kind in ("timing","course")
    if device=="cuda" and sys.platform=="win32":
        raise ValueError("use the guarded study runner for local CUDA")
    started=time.monotonic()
    w.disk(root)
    info=w.prepare(root,device)
    timing=kind=="timing"
    assert timing or info["weights"]!="random"
    net=w.build(root,info,device,device=="cuda").requires_grad_(False).train()
    layer=w.select(net)
    initial=w.flat(net)
    initial_tail=w.flat(layer)
    frozen=w.flat(net,layer)
    layer.requires_grad_(True)
    opt=torch.optim.AdamW(layer.parameters(),lr=0.,betas=(.9,.95),weight_decay=.01,fused=device=="cuda")
    tokens,answers=w.stream(root,v,device)
    prefix=phase=="pre"
    split=1 if timing else 60
    last=split+10 if timing or prefix else w.STEPS
    protocol=dict(seed=info["seed"],input=w.digest(root/"manifest.json"),parent=initial,
             setup=kind,device=device,course=v,framework=str(torch.__version__),batch=w.BATCH,
             ticks=w.TICKS,split=split,editable=w.CHANGE,total=w.AMOUNT,original=initial_tail,
             immutable=frozen,serial=int(device=="cpu"),steps=w.STEPS)
    p=root/(kind+"_"+v)
    if prefix:
        p.mkdir(exist_ok=False)
        state=net.initial(w.BATCH)
    else:
        state,old=restore(p,protocol,layer,opt,device)
    first=1 if prefix else split+1
    entries=[]
    elapsed=[]
    w.sync(device)
    ready=time.monotonic()
    for k in range(first,last+1):
        if k%16==1:
            w.disk(root)
        begin=time.monotonic()
        state,q=step(net,layer,opt,tokens[k-1],answers[k-1],state,k)
        w.sync(device)
        now=time.monotonic()
        entries.append(q)
        elapsed.append(now-begin)
        if k==split:
            anchor=proof(layer,opt,state)
            d=dict(method=protocol,at=k,model=layer.state_dict(),opt=opt.state_dict(),
                   random=torch.random.get_rng_state(),live=state,
                   cuda=torch.cuda.get_rng_state() if device=="cuda" else None)
            with (p/"saved.pt").open("xb") as f:
                torch.save(d,f)
            del d
            checkpoint=w.digest(p/"saved.pt")
        if k==split+10:
            witness=proof(layer,opt,state)
            if not prefix:
                anchor,checkpoint=old["anchor"],old["checkpoint"]
                assert witness==old["witness"] and old["updates"][-10:]==entries[:10]
        if k in (1,2,11,60,70,120,240,360):
            print(kind,v,phase,k,round(q["loss"],6),round(now-started,3),flush=True)
    assert w.flat(net,layer)==frozen and w.flat(layer)!=initial_tail
    if not prefix:
        final=w.dump_flat(p/"editable.f32",layer)
        assert (p/"editable.f32").stat().st_size==w.CHANGE*4
    else:
        final=w.flat(layer)
    receipt=dict(method=protocol,saved=split if prefix else last,first=first,last=last,
        checkpoint=checkpoint,anchor=anchor,witness=witness,trained=final,ready=ready-started,
        seconds=elapsed,wall=time.monotonic()-started,updates=entries,
        peak=torch.cuda.max_memory_allocated() if device=="cuda" else 0)
    w.write(p/(phase+".json"),receipt)


if __name__=="__main__":
    run(Path(sys.argv[1]),*sys.argv[2:])
