"""Deterministic local TREADLE fit on fixed response currents, no evaluation cases."""
from pathlib import Path
import random,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from treadle_cache import cell,torch,read,save,fingerprint,sha,get,identity,folder,w,pin,LEN,F
from farthread_fit import snapshot,checkpoint,guard


def code():
    return sha(Path(__file__))


def choose(groups,i):
    rng=random.Random(77303+917*i)
    pools=[torch.where(groups==k)[0].tolist()for k in range(4)]
    return [[rng.choice(v)for v in pools for _ in range(12)]for j in range(w.STEPS)]


def update(net,opt,cache,idx):
    opt.zero_grad(set_to_none=True)
    x,y,p=(cache[k].index_select(0,idx)for k in ("x","y","previous"))
    out=[]
    for t in range(LEN):
        z,p,d=net(x[:,t],p)
        out.append((z,d))
    logits,delta=[torch.stack(s,1)for s in zip(*out)]
    active=(x[:,:,-1]>0)&(y!=-100)
    assert active.any(1).all()
    cost=F.cross_entropy(logits[active],y[active])
    price=delta[active].square().mean()
    loss=cost+.01*price
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    assert torch.isfinite(loss) and torch.equal(logits[~active],x[:,:,:17][~active])
    opt.step()
    return dict(loss=float(loss.detach()),cost=float(cost.detach()),change=float(price.detach()),
                size=int(active.sum()),norm=float(norm),
                earlier=int((x[:,:,:17][active].argmax(1)==y[active]).sum()),
                exact=int((logits[active].argmax(1)==y[active]).sum()))


def fit(home,i,arm,phase):
    assert arm in w.ARMS and phase in ("pre","fit")
    start=time.monotonic()
    temps=[guard(home)]
    d=folder(home,i,arm)
    d.mkdir(exist_ok=True)
    dest=d/f"{phase}.json"
    cache,meta=get(home,i)
    order=choose(cache["groups"],i)
    seed=9128+137*i
    torch.manual_seed(seed)
    net=cell.Advance(arm)
    cfg=dict(course=meta["payload"],origin=identity(i),arm=arm,engine=str(torch.__version__),
             seed=seed,order=pin(order),file=meta["file"],rate=.01,added=cell.EXTRA,steps=w.STEPS,
             first=fingerprint(net.state_dict()),train=code())
    opt=torch.optim.Adam(net.parameters(),lr=.01,foreach=False)
    early=phase=="pre"
    if dest.exists():
        was=read(dest)
        assert was["cfg"]==cfg
        checkpoint(d,100 if early else w.STEPS,cfg,was["mark"])
        return
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        initial=checkpoint(d,100,cfg,pre["mark"])
        net.load_state_dict(initial["net"])
        opt.load_state_dict(initial["opt"])
        trace=pre["rows"][:100]
        assert initial["log"]==pin(trace)
    for j in range(len(trace)+1,(110 if early else w.STEPS)+1):
        if j%256==0:
            temps.append(guard(home))
            assert time.monotonic()-start<3600
        row=update(net,opt,cache,torch.tensor(order[j-1]))
        row.update(j=j)
        if j in (1,w.STEPS)or 100<=j<=110:
            row.update(net=fingerprint(net.state_dict()),optim=fingerprint(opt.state_dict()))
        if j==1:assert row["change"]==0 and row["earlier"]==row["exact"]
        if j==2:assert all(x.grad is not None and x.grad.norm()>0 for x in net.parameters())
        if 101<=j<=110 and not early:assert row==pre["rows"][j-1]
        trace.append(row)
        if j in (100,w.STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    temps.append(guard(home))
    secs=time.monotonic()-start
    assert secs<3600
    save(dest,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=secs,peak=max(temps)))
    print("TREADLE",i,arm,phase,len(trace),round(trace[-1]["loss"],4),round(secs,2),flush=True)


def load(home,i,arm,device="cpu"):
    d=folder(home,i,arm)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==arm and cfg["origin"]==identity(i)
    assert cfg["train"]==code()and cfg["added"]==cell.EXTRA and end["replay"]==10
    assert len(end["rows"])==w.STEPS and pre["rows"]==end["rows"][:110]
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    for f,j in ((pre,100),(end,w.STEPS)):
        r=checkpoint(d,j,cfg,f["mark"])
        assert r["log"]==pin(f["rows"][:j])and fingerprint(r["net"])==f["rows"][j-1]["net"]
    net=cell.Advance(arm)
    net.load_state_dict(r["net"])
    return net.eval().requires_grad_(False).to(device),end


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for n in map(int,sys.argv[3:]):
        for arm in w.ARMS:fit(Path(sys.argv[1]),n,arm,sys.argv[2])
