"""RAILPASS. Rehearse two existing legs. No supplied station at evaluation."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_run as g
from grover_run import torch,c,F
import test_railpass_public as s


def loc(home,i,learner,a):
    assert i in (1,2,3)and learner in s.FAMILIES and a in s.KEEP
    return home/f"v2railpass{i}"/learner/a


def selected(scores):
    d=scores.detach().double()
    assert torch.isfinite(d).all()
    v=d.topk(2,dim=-1).values
    choice=d.argmax(-1)
    return choice,choice.masked_fill(v[:,0]-v[:,1]<=1.e-6,c.N)


def update(net,opt,x,y,arm,j):
    net.train()
    opt.zero_grad(set_to_none=True)
    idx=s.course()[j-1]
    second=x[idx]
    assert torch.equal(second[:,0],y+1)
    if arm=="list":
        _,hold=net(x[:,:2])
        a,_=net(x[:,2:],hold)
        b,_=net(second[:,1:],hold)
    else:
        a,hold=net(x)
        b,_=net(second,hold if arm=="self"else None)
    loss=.5*(F.cross_entropy(a,y)+F.cross_entropy(b,y[idx]))
    loss.backward()
    size=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    row=dict(step=j,loss=float(loss.detach()),size=float(size),
           a=int((selected(a)[1]==y).sum()),b=int((selected(b)[1]==y[idx]).sum()))
    if 100<j<=110:
        row["model"]=g.digest(net.state_dict())
        row["optimizer"]=g.digest(opt.state_dict())
    return row


def save(d,cfg,net,opt,history):
    j=len(history)
    assert j in (100,s.STEPS)
    h=g.save(d/f"step{j}.pt",dict(weights=net.state_dict(),optimizer=opt.state_dict(),
            random=torch.get_rng_state(),history=history))
    g.save(d/f"step{j}.json",dict(step=j,config=c.seal(cfg),weights=g.digest(net.state_dict()),
          optimizer=g.digest(opt.state_dict()),file=h,history=c.seal(history)))


def resume(d,cfg,net,opt,j):
    f=d/f"step{j}.pt"
    t=g.read(f.with_suffix(".json"))
    assert t["config"]==c.seal(cfg)and t["step"]==j and g.sha(f)==t["file"]
    obj=torch.load(f,map_location="cpu",weights_only=True)
    net.load_state_dict(obj["weights"])
    opt.load_state_dict(obj["optimizer"])
    torch.set_rng_state(obj["random"])
    assert t["weights"]==g.digest(net.state_dict())and t["optimizer"]==g.digest(opt.state_dict())
    assert len(obj["history"])==j and c.seal(obj["history"])==t["history"]
    return obj["history"]


@torch.no_grad()
def exam(net,back):
    net.eval()
    opening,orders=s.cards()
    prompt=torch.full((s.N,),47,dtype=torch.long)
    result={}
    for test in (reversed(s.TESTS)if back else s.TESTS):
        state=None
        here=torch.tensor(opening)+1
        out=[]
        for j,service in enumerate(orders,1):
            command=torch.tensor(service)+24
            if test=="self":
                z,state=net(torch.stack((here,command,prompt),1),state)
            else:
                x=torch.stack((here,command),1)if j==1 else command[:,None]
                _,state=net(x,state)
                z,_=net(prompt[:,None],state)
            choice,report=selected(z)
            here=choice+1
            out.append(dict(leg=j,output=c.code(report.tolist())))
        result[test]=out
    return result


def run(h,i,f,a,mode):
    begin=time.monotonic()
    assert mode in ("fit","exam","repeat")
    assert shutil.disk_usage(h).free>17*2**30 and not any((v/".git").exists()for v in (h,*h.parents))
    d=loc(h,i,f,a)
    d.mkdir(parents=True,exist_ok=True)
    base=g.site(h,i,f)
    config,net,trained,xs,ys=g.make(i,f)
    file=base/"check.json"
    verified=g.read(file)
    assert verified["config"]==config and verified["original"]==g.sha(base/"fit.json")
    snap=g.restore(base,config,net,trained,c.TOTAL)
    assert g.same(net,xs,ys,c.TOTAL,snap["curve"][-1])
    assert g.assess(net,xs[2],ys[2],"reserved")==verified["exam"]
    cfg=dict(seed=i,learner=f,arm=a,base=g.sha(file),initial=g.digest(net.state_dict()),
             stimuli=c.seal(s.course()),code={k:g.sha(Path(__file__).with_name(k+".py"))for k in
                   ("railpass_run","test_railpass_public","grover_run","grover_cases","book_cell","book_scan")},
             version=str(torch.__version__),steps=s.STEPS,rate=.0003,decay=.2)
    dest=d/(mode+".json")
    if dest.exists():
        assert g.read(dest)["config"]==cfg
        return
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.2,foreach=False)
    x,y=xs[0],ys[0]
    if mode=="fit":
        assert a!="frozen"
        rows=[]
        for j in (s.STEPS,100):
            if (d/f"step{j}.json").exists():
                rows=resume(d,cfg,net,opt,j)
                break
        offset=len(rows)
        for j in range(offset+1,s.STEPS+1):
            rows.append(update(net,opt,x,y,a,j))
            if j in (100,s.STEPS):save(d,cfg,net,opt,rows)
        elapsed=time.monotonic()-begin
        g.save(dest,dict(config=cfg,rows=rows,seconds=elapsed,offset=offset))
        print("RAILPASS",i,f,a,mode,round(elapsed,2),round(rows[-1]["loss"],5),flush=True)
        return
    if a!="frozen":
        fit=g.read(d/"fit.json")
        assert fit["config"]==cfg
        rows=resume(d,cfg,net,opt,100)
        for j in range(101,111):rows.append(update(net,opt,x,y,a,j))
        assert rows==fit["rows"][:110]
        assert resume(d,cfg,net,opt,s.STEPS)==fit["rows"]
    net.eval()
    raw=[g.assess(net,u,v,"hits")for u,v in zip(xs,ys,strict=True)]
    data=exam(net,mode=="repeat")
    rows={k:s.panel(z,{},raw[1]["hits_answers"])for k,z in data.items()}
    result={k:[(p["chain"]if k=="self"else p["endpoint"])for p in q if p["leg"]in (2,8,16,32)]for k,q in rows.items()}
    proof=dict(ordinary=raw,output=data,route=c.seal(s.cards()),weights=g.digest(net.state_dict()),result=result)
    if mode=="repeat":assert proof==g.read(d/"exam.json")["proof"]
    elapsed=time.monotonic()-begin
    g.save(dest,dict(config=cfg,proof=proof,seconds=elapsed))
    print("RAILPASS",i,f,a,mode,[v["hits"]for v in raw],result,round(elapsed,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in sys.argv[3:]:
        i,f,a=spec.split("/")
        run(Path(sys.argv[1]),int(i),f,a,sys.argv[2])
