"""CAUCUSR. Learn a short associative return on frozen KINSHIP. No labels in recall."""
import sys, time, shutil, os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caucus import k, c, cut, rollout, tape, norm, code as parent_code, torch, F, verify_pairing
from kinship_run import read, save, sha, digest
from caucusr_grade import MODES, fit_flags

nn=torch.nn
LR=.003
BATCH=96
END=1600
SEED=8643331


def code():
    return {**parent_code(),**{n:sha(Path(__file__).with_name(n+".py"))
                               for n in ("caucusr","caucusr_grade")}}


def origin(h,i,arm):
    s=k.site(h,i,arm,"islands")
    cfg,net,opt,_,_,sets,_,_,_,train=k.make(i,arm,"islands")
    last=k.restore(s,cfg,net,opt,c.N)
    prior=read(s/"exam.json")["proof"]
    assert prior==read(s/"repeat.json")["proof"] and prior["original"]==sha(s/"fit.json")
    assert last["curve"]==read(s/"fit.json")["curve"] and read(s/"fit.json")["config"]==cfg
    net.eval().requires_grad_(False)
    data=dict(trained=train,independent=sets[2],other=sets[3])
    for rows in data.values():verify_pairing(rows)
    return net,data,prior


def location(h,i,arm,kind):
    assert i in (1,2,3) and arm in ("rc","gru") and kind in ("joint","pool")
    return h/f"v2caucusr{i}"/arm/kind


class Join(nn.Module):
    """Two possible directions. Apply the same parameters at every contact."""
    def __init__(self,pooled):
        super().__init__()
        self.path=nn.Linear(64,35)
        self.pooled=pooled

    def contacts(self,items):
        p,x=items[:,:-1],items[:,1:]
        routes=self.path(torch.cat((p,x),dim=2))
        gates=routes[:,:,:2].sigmoid()
        val=torch.cat((p*gates[:,:,:1],x*gates[:,:,1:]),dim=1)
        if self.pooled:
            a=x.mean(1,keepdim=True).expand_as(x)
            b=p.mean(1,keepdim=True).expand_as(p)
        else:
            a,b=x,p
        m=torch.bmm(val.transpose(1,2),torch.cat((a,b),dim=1))
        q=norm(torch.tanh(routes[:,-1,2:34]))
        gain=2*routes[:,-1,-1:].sigmoid()
        return m,q,gain,gates

    def read(self,m,q,e):
        r=torch.bmm(m,q[:,:,None]).squeeze(-1)
        return norm(r)@e.T

    def forward(self,e,x,base):
        m,q,g,_=self.contacts(e[x])
        v=self.read(m,q,e)
        return base+g*v,v


def reference(z):
    return (z-z.mean(1,keepdim=True))/(z.amax(1,keepdim=True)-z.amin(1,keepdim=True)).clamp_min(1.e-6)


def initialise(net,data,prior,i,arm,kind):
    torch.manual_seed(SEED+100*i)
    contact=Join(kind=="pool")
    opt=torch.optim.Adam(contact.parameters(),lr=LR,foreach=False)
    order=torch.randint(len(data["trained"]),(END,BATCH))
    cfg=dict(seed=i,arm=arm,kind=kind,rng=SEED+100*i,base=digest(net.state_dict()),parent=c.seal(prior),
        stimuli=c.seal(data),code=code(),new=sum(v.numel() for v in contact.parameters()),
        old=sum(v.numel() for v in net.parameters()),initial=digest(contact.state_dict()),
        training=digest(order),batch=BATCH,rate=LR,clip=1,steps=END,engine=str(torch.__version__))
    return contact,opt,cfg,order


def lesson(net,data):
    x,y=k.arrays(data["trained"])
    base=torch.cat([net(b)[0][:,-1] for b in x.split(432)])
    return norm(net.embedding.weight),x,y[:,0],reference(base)


def learn(contact,opt,items,idx,j):
    e,x,y,z=items
    mixed,v=contact(e,x[idx],z[idx])
    target=y[idx]
    a=F.cross_entropy(12*mixed,target)
    b=F.cross_entropy(12*v,target)
    opt.zero_grad(set_to_none=True)
    (a+b).backward()
    g=nn.utils.clip_grad_norm_(contact.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    row=dict(step=j,loss=float(a.detach()),path=float(b.detach()),grad=float(g),
             mixed=int((cut(mixed.detach())==target).sum()),alone=int((cut(v.detach())==target).sum()))
    if 100<j<=110:
        row.update(net=digest(contact.state_dict()),opt=digest(opt.state_dict()),batch=digest(idx),
                   output=digest((mixed,v)))
    return row


def lesson_run(d,mode,model,opt,cfg,order,items):
    pilot=mode=="pre"
    t=time.monotonic()
    if pilot:
        start,end,curve,tape0=1,110,[],[]
    else:
        pre=read(d/"pre.json")
        assert pre["config"]==cfg and len(pre["tape"])==10
        snap=k.restore(d,cfg,model,opt,100)
        start,end,curve,tape0=101,END,snap["curve"],[]
        assert curve==pre["curve"] and not snap["tape"]
    for j in range(start,end+1):
        row=learn(model,opt,items,order[j-1],j)
        if j==1: assert row["grad"]>0
        if j==1 or not j%100:curve.append(row)
        if 100<j<=110:tape0.append(row)
        if j==100 or j==END:
            if (d/f"step{j}.json").exists():
                old=read(d/f"step{j}.json")
                assert old["net"]==digest(model.state_dict()) and old["opt"]==digest(opt.state_dict())
                assert old["config"]==c.seal(cfg) and old["curve"]==c.seal(curve)
                assert old["file"]==sha(d/f"step{j}.pt")
            else:
                k.parent.snapshot(d,cfg,model,opt,j,curve,tape0,[time.monotonic()-t])
        if not pilot and j==110:assert tape0==pre["tape"]
    return dict(config=cfg,curve=curve,tape=tape0,final=digest(model.state_dict()))


@torch.no_grad()
def batch(net,model,x,reverse):
    assert len(x)%16==0
    e=norm(net.embedding.weight)
    z,state=net(x)
    base=reference(z[:,-1])
    m,q,g,gates=model.contacts(e[x])
    assert torch.isfinite(m).all() and torch.isfinite(g).all() and torch.isfinite(q).all()
    ids=torch.arange(len(x))
    native=cut(z[:,-1])
    v=model.read(m,q,e)
    logits=dict(native=z[:,-1],bypass=z[:,-1]+0*v,alone=v,
        learned=base+g*v,clone=base+g*model.read(m.clone(),q.clone(),e),
        transpose=base+g*model.read(m.transpose(1,2).contiguous(),q,e),
        exchange=base+g*model.read(m[ids^12],q,e),intent=base+g*model.read(m,q[ids^2],e))
    assert set(logits)==set(MODES)
    vals={}
    for a in (reversed(MODES)if reverse else MODES):
        scores=logits[a]
        assert torch.isfinite(scores).all()
        vals[a]=tape(rollout(net,cut(scores),state))
    assert vals["native"]==vals["bypass"] and vals["clone"]==vals["learned"]
    assert torch.equal(cut(logits["bypass"]),native)
    return vals,torch.cat((g,gates.flatten(1)),1)


def visit(net,model,rows,order,reverse,prior):
    x,_=k.arrays(rows)
    if order:x=x[:,[1,0,3,2,4,5]]
    starts=list(range(0,len(rows),432))
    parts={t:batch(net,model,x[t:t+432],reverse)for t in (reversed(starts)if reverse else starts)}
    vals={a:sum((parts[j][0][a]for j in starts),[])for a in MODES}
    if not order:assert vals["native"]==prior
    stats=torch.cat([parts[j][1]for j in starts])
    packed=fit_flags(rows,vals)
    return dict(outputs=vals,flags=c.seal(packed),raw=digest(stats),
                mean=stats.double().mean(0).tolist())


def examine(d,model,opt,cfg,order,items,net,data,prior,reverse):
    fit=read(d/"fit.json")
    assert fit["config"]==cfg and fit["tape"]==read(d/"pre.json")["tape"]
    k.restore(d,cfg,model,opt,100)
    for j,r in enumerate(fit["tape"],101):assert learn(model,opt,items,order[j-1],j)==r
    snap=k.restore(d,cfg,model,opt,END)
    assert snap["curve"]==fit["curve"] and snap["tape"]==fit["tape"]
    out={}
    labels=(*data,"reversed")
    model.eval()
    for name in (reversed(labels)if reverse else labels):
        key="independent" if name=="reversed" else name
        out[name]=visit(net,model,data[key],name=="reversed",reverse,prior["cases"][key])
    assert digest(model.state_dict())==fit["final"]
    return dict(config=cfg,views=out,fit=sha(d/"fit.json"),writer=fit["final"],pre=sha(d/"pre.json"))


def run(h,mode,tasks):
    assert mode in ("pre","fit","exam","repeat")
    assert h==h.resolve()==Path(os.environ["CIRCUIT_V2_HOME"])
    assert not any((d/".git").exists() for d in (h,*h.parents))
    born=time.monotonic()
    for task in tasks:
        no,arm=task.split("/")
        i=int(no)
        assert i in (1,2,3) and arm in ("rc","gru")
        net,data,prior=origin(h,i,arm)
        items=lesson(net,data)
        rev=mode=="repeat"
        for kind in (("pool","joint")if rev else ("joint","pool")):
            d=location(h,i,arm,kind)
            d.mkdir(exist_ok=True,parents=True)
            path=d/(mode+".json")
            t=time.monotonic()
            assert t-born<10800 and shutil.disk_usage(h).free>17*2**30
            model,opt,cfg,order=initialise(net,data,prior,i,arm,kind)
            if path.exists():
                assert read(path)["config"]==cfg
                print("verified",task,kind,mode,flush=True)
                continue
            if mode in ("pre","fit"):
                fact=lesson_run(d,mode,model,opt,cfg,order,items)
            else:
                fact=examine(d,model,opt,cfg,order,items,net,data,prior,rev)
                if rev:assert fact=={k:v for k,v in read(d/"exam.json").items()if k!="seconds"}
            assert digest(net.state_dict())==cfg["base"]
            assert time.monotonic()-born<10800
            save(path,dict(**fact,seconds=time.monotonic()-t))
            print("CAUCUSR",mode,task,kind,round(time.monotonic()-t,2),flush=True)


def check():
    torch.manual_seed(307)
    for pooled in (False,True):
        layer=Join(pooled)
        for i in (1,2,3):
            rows=k.z.panels(i,"islands",k.z.make(i))[3][:32]
            verify_pairing(rows)
            u,_=k.arrays(rows)
            for gru in (True,False):
                net=k.parent.Actor(gru).eval().requires_grad_(False)
                e=norm(net.embedding.weight)
                x=e[u]
                m,q,g,_=layer.contacts(x)
                other=torch.zeros_like(m)
                avg=x[:,1:].mean(1)
                old=x[:,:-1].mean(1)
                for t in range(1,6):
                    a,b=x[:,t-1],x[:,t]
                    z=layer.path(torch.cat((a,b),1))
                    ab,ba=z[:,:2].sigmoid().unbind(1)
                    x0,y0=(old,avg) if pooled else (a,b)
                    other+=ab[:,None,None]*a[:,:,None]*y0[:,None,:]
                    other+=ba[:,None,None]*b[:,:,None]*x0[:,None,:]
                torch.testing.assert_close(m,other,atol=3.e-7,rtol=1.e-5)
                torch.testing.assert_close(q,norm(z[:,2:34].tanh()))
                torch.testing.assert_close(g,2*z[:,-1:].sigmoid())
                measured,_=batch(net,layer,u,False)
                again,_=batch(net,layer,u,True)
                assert measured==again and measured["native"]==k.generate(net,u)
                fit_flags(rows,measured)
                layer.zero_grad()
                (layer.read(m,q,e)*g).square().sum().backward()
                assert (layer.path.weight.grad.abs().sum(1)>0).all()
                assert all(p.grad is None for p in net.parameters())
                assert sum(p.numel()for p in layer.parameters())==2275
    print("CAUCUSR association algebra, cold bypass, parent freeze and replay checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["check"]:check()
    else:
        assert len(sys.argv)>3
        run(Path(sys.argv[1]),sys.argv[2],sys.argv[3:])
