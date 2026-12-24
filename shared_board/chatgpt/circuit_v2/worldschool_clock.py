"""WORLDSCHOOL. Local performance only. No experimental data or fitted weights leave here."""
from pathlib import Path
import sys,os,math,shutil,subprocess,time,copy
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seafold_wire as w
from seafold_trial import proof,detach


def guard(h):
    assert shutil.disk_usage(h).free>=17*2**30
    s=subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True)
    assert 0<int(s)<86
    return int(s)


def tick(net,part,opt,x,y,state,j):
    torch.cuda.synchronize()
    t=time.monotonic()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out,new=net(x,state)
    pieces=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    hit=y.ne(-100)
    assert hit.any(1).all()
    loss=(pieces.view_as(y).sum(1)/hit.sum(1)).mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
    opt.step()
    state=detach(new)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-t
    detail=dict(n=j,loss=loss.item(),norm=norm.item(),labels=int(hit.sum()),checkpoint=proof(part,opt,state))
    print("WORLDSCHOOL",j,round(elapsed,3),torch.cuda.max_memory_allocated(),flush=True)
    return detail,elapsed,state


@torch.no_grad()
def free(net,x,state,legal):
    start=time.monotonic()
    # New synthetic opening, free generation after the first visible speaker boundary.
    t=int((x[0]==2).nonzero().flatten()[0])
    prefix=x[:1,:t+1]
    assert prefix[0,0]==0
    zero=net.initial(1)
    all_at_once,carry=net(prefix,zero)
    s=net.initial(1)
    path=[]
    for token in prefix.unbind(1):
        logits,s=net(token[:,None],s)
        path.append(logits)
    err=(torch.cat(path,1)-all_at_once).abs().max().item()
    assert err<.005,err
    out=[]
    for _ in range(24):
        a=logits[:,0].masked_fill(~legal,-torch.inf).argmax(-1)
        out.append(int(a))
        if a.item()==3:break
        logits,s=net(a[:,None],s)
    assert all(a==3 or 8<=a<4096 for a in out)
    return dict(steps=t+1,length=len(out),free=w.stamp(out),err=err),time.monotonic()-start


def run(h,n):
    assert n in (12,8,6,4)
    start=time.monotonic()
    base=h/"v2seafoldcourse1"
    dest=h/"v2worldschool"
    dest.mkdir(exist_ok=True)
    p=dest/("time%d.json"%n)
    assert not p.exists()
    t0=guard(h)
    info=w.prepare(base,"cuda")
    assert info["weights"]==w.PARENTS[0]==w.digest(h/"v2seafoldapproved1"/"accepted.f32")
    assert torch.cuda.mem_get_info()[0]>=6*2**30
    net=w.build(base,info,"cuda",False).requires_grad_(False)
    part=w.select(net).requires_grad_(True)
    rest=w.flat(net,part)
    assert sum(v.numel()for v in part.parameters())==w.CHANGE
    state=net.initial(n)
    dim=sum(t.numel()for group in state for t in group)//n
    assert dim==28197,dim
    opt=torch.optim.Adam(part.parameters(),lr=.0001,foreach=False)
    x,y=w.stream(base,"aligned","cuda")
    x=F.pad(x[:3,:n].contiguous(),(0,32))
    y=F.pad(y[:3,:n].contiguous(),(0,32),value=-100)
    legal=torch.tensor(w.read(base/"queries.json")["legal"],dtype=torch.bool,device="cuda")
    assert x.shape==y.shape==(3,n,256)
    torch.cuda.reset_peak_memory_stats()
    rows=[]
    seconds=[]
    temps=[t0]
    for j in range(3):
        detail,duration,state=tick(net,part,opt,x[j],y[j],state,j+1)
        if j==0:restart=copy.deepcopy((part.state_dict(),opt.state_dict(),state))
        temps.append(guard(h))
        rows.append(detail)
        seconds.append(duration)
    a,ta=free(net,x[1],state,legal)
    part.load_state_dict(restart[0])
    opt.load_state_dict(restart[1])
    state=restart[2]
    assert proof(part,opt,state)==rows[0]["checkpoint"]
    for j in range(1,3):
        detail,duration,state=tick(net,part,opt,x[j],y[j],state,j+1)
        assert rows[j]==detail
        seconds.append(duration)
        temps.append(guard(h))
    b,tb=free(net,x[1],state,legal)
    assert a==b and w.flat(net,part)==rest and w.flat(net)!=w.PARENTS[0]
    doc=dict(seed=1,rows=n,ticks=256,updates=rows,sample=a,teacher=info["data"]["aligned.i16"],
        parent=w.PARENTS[0],steps=seconds,generation=[ta,tb],peak=torch.cuda.max_memory_allocated(),
        reserve=torch.cuda.max_memory_reserved(),ambient=temps,state=dim,params=w.AMOUNT,active=w.CHANGE,
        code=w.digest(Path(__file__)),baseline=w.stamp(w.code()),elapsed=time.monotonic()-start)
    w.write(p,doc)
    print("checked",dim,a,doc["peak"],seconds,ta,tb,round(doc["elapsed"],2))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]))
