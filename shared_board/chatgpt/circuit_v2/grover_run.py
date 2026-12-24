"""GROVER. Fixed full batch, deterministic local CPU, no new examples after the first step."""
from pathlib import Path
import sys,os,json,hashlib,time,math,shutil
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
import book_cell as b

DECK="ecda3e2ea79fab267cb76b156d87d25a0641dc0f1c0f7b7cdee6df1d934c9db0"
SAVES=c.SAVES


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(obj):
    h=hashlib.sha256()
    def bump(a):
        if torch.is_tensor(a):
            h.update(repr((str(a.dtype),tuple(a.shape))).encode())
            h.update(a.detach().contiguous().numpy().tobytes())
        elif isinstance(a,(tuple,list,dict)):
            h.update(type(a).__name__.encode())
            if isinstance(a,dict):
                for k,v in sorted(a.items()):bump(k);bump(v)
            else:
                for z in a:bump(z)
        else:h.update(repr(a).encode())
        h.update(b"/")
    bump(obj)
    return h.hexdigest()


def save(p,obj):
    assert not p.exists()
    tmp=p.with_suffix(".pending"+str(os.getpid()))
    with tmp.open("xb")as f:
        if p.suffix==".pt":torch.save(obj,f)
        else:f.write(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(p)
    return sha(p)


def read(p):
    return json.loads(p.read_bytes())


def scripts():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in ("grover_cases","grover_run","book_cell","book_scan")}


def site(home,i,a):
    assert i in (1,2,3)and a in c.MODES
    return home/f"v2grover{i}"/a


class Small(b.Rail):
    def __init__(self):
        nn.Module.__init__(self)
        self.d,self.depth=32,2
        self.embedding=letters()
        self.layers=nn.ModuleList(b.Contacts(32,2,False)for _ in range(2))

    def forward(self,x,state=None):
        v,state=self.sense(x,state)
        return F.linear(v[:,-1],self.embedding.weight[1:24]),state


def letters():
    v=nn.Embedding(48,32)
    nn.init.normal_(v.weight,std=.025)
    return v


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=letters()
        self.layer=nn.GRU(32,64,batch_first=True)
        self.project=nn.Linear(64,32,bias=False)

    def forward(self,x,state=None):
        v,h=self.layer(self.embedding(x)*math.sqrt(32),state)
        return F.linear(b.norm(self.project(v[:,-1])),self.embedding.weight[1:24]),h


def make(i,a):
    torch.manual_seed(328274+i)
    net=Baseline()if a in ("gru","plain")else Small()
    decay=0. if a in ("raw","plain")else .2
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=decay,foreach=False)
    seq=c.deck()
    assert c.seal(seq)==DECK
    cards=[torch.tensor([[1+x,24+y,47]for x,y,_ in g])for g in seq]
    labels=[torch.tensor(z)for z in c.labels(a)]
    at=cards[0][:5]
    with torch.no_grad():
        all_steps,tail=net(at)
        _,mid=net(at[:,:2])
        final,end=net(at[:,2:],mid)
        gap=float((all_steps-final).abs().max())
        assert gap<1.e-5 and torch.equal(all_steps.argmax(-1),final.argmax(-1))
    config=dict(seed=i,arm=a,deck=DECK,model="gru"if a in ("gru","plain")else"rc",
        train=c.seal(c.labels(a)[0]),first=digest(net.state_dict()),embedding=digest(net.embedding.weight),
        parameters=b.count(net),states=64 if a in ("gru","plain")else 128,initial_gap=gap,
        lr=.003,decay=decay,clip=1.,batch=300,total=c.TOTAL,hardware="cpu",version=str(torch.__version__),
        scripts=scripts())
    return config,net,opt,cards,labels


def step(net,opt,x,y):
    net.train()
    opt.zero_grad(set_to_none=True)
    z,_=net(x)
    loss=F.cross_entropy(z,y)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(norm),int(((z.detach().topk(2).values.diff().squeeze(1).abs()>1.e-6)&(z.detach().argmax(1)==y)).sum())


@torch.no_grad()
def assess(net,x,y,label):
    z,h=net(x)
    v=z.double()
    assert torch.isfinite(v).all()
    best=v.topk(2,dim=1)
    valid=best.values[:,0]-best.values[:,1]>1.e-6
    chosen=torch.where(valid,v.argmax(-1),c.N)
    lp=v.log_softmax(-1)
    ref=lp.gather(1,y[:,None])
    d=dict(nll=-ref.mean().item(),prob=ref.exp().mean().item(),ties=int((~valid).sum()),
           entropy=-(lp*lp.exp()).sum(1).mean().item(),answers=c.code(chosen.tolist()),trace=digest((z,h)))
    return {label:int((chosen==y).sum()),**{label+"_"+k:g for k,g in d.items()}}


@torch.no_grad()
def test(net,xs,ys,j):
    net.eval()
    return dict(step=j,model=digest(net.state_dict()),norm=math.sqrt(sum(float(v.double().square().sum())for v in net.parameters())),
                **assess(net,xs[0],ys[0],"practice"),**assess(net,xs[1],ys[1],"monitor"))


def same(net,xs,ys,j,row):
    return dict(**test(net,xs,ys,j),peak=row["peak"],floor=row["floor"])==row


def restore(d,config,net,opt,j):
    s=d/f"step{j}.pt"
    ticket=read(s.with_suffix(".json"))
    assert sha(s)==ticket["file"]and ticket["step"]==j and ticket["config"]==c.seal(config)
    obj=torch.load(s,map_location="cpu",weights_only=True)
    assert digest(obj["params"])==ticket["net"]and digest(obj["opt"])==ticket["opt"]
    net.load_state_dict(obj["params"])
    opt.load_state_dict(obj["opt"])
    torch.set_rng_state(obj["random"])
    assert digest(net.state_dict())==ticket["net"]and digest(opt.state_dict())==ticket["opt"]
    assert c.seal(obj["curve"])==ticket["curve"]
    return obj


def run(home,i,a,phase):
    assert phase in ("fit","check")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=site(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    cfg,net,opt,xs,ys=make(i,a)
    out=d/(phase+".json")
    if out.exists():
        assert read(out)["config"]==cfg
        if phase=="check":assert read(out)["original"]==sha(d/"fit.json")
        print("already checked",phase,i,a,flush=True)
        return
    offset=0
    durations=[]
    tape=[]
    if phase=="fit":
        curve=[dict(**test(net,xs,ys,0),peak=0.,floor=-1)]
        for j in reversed(SAVES):
            if not (d/f"step{j}.json").exists():continue
            z=restore(d,cfg,net,opt,j)
            curve,tape,durations=z["curve"],z["tape"],z["seconds"]
            assert same(net,xs,ys,j,curve[-1])
            offset=j
            break
        stamp=time.monotonic()
        peak=0.
        floor=300
        for j in range(offset+1,c.TOTAL+1):
            loss,size,count=step(net,opt,xs[0],ys[0])
            peak=max(peak,size)
            floor=min(floor,count)
            if 100<j<=110:tape.append(dict(step=j,loss=loss,grad=size,net=digest(net.state_dict()),optimizer=digest(opt.state_dict())))
            if j%25==0:
                curve.append(dict(**test(net,xs,ys,j),peak=peak,floor=floor))
                peak=0.
                floor=300
                durations.append(time.monotonic()-stamp)
                stamp=time.monotonic()
            if j in SAVES:
                assert shutil.disk_usage(home).free>17*2**30
                params=net.state_dict()
                adam=opt.state_dict()
                ticket=save(d/f"step{j}.pt",dict(params=params,opt=adam,random=torch.get_rng_state(),
                        curve=curve,tape=tape,seconds=durations))
                save(d/f"step{j}.json",dict(step=j,config=c.seal(cfg),net=digest(params),opt=digest(adam),
                        file=ticket,curve=c.seal(curve)))
            if j in (100,110)or j%500==0:
                print("GROVER",i,a,j,curve[-1]["practice"],curve[-1]["monitor"],round(time.monotonic()-t0,1),flush=True)
        assert len(curve)==1281 and len(tape)==10
        save(out,dict(config=cfg,offset=offset,curve=curve,tape=tape,durations=durations,elapsed=time.monotonic()-t0))
    else:
        fit=read(d/"fit.json")
        assert fit["config"]==cfg
        obj=restore(d,cfg,net,opt,100)
        assert obj["curve"]==fit["curve"][:5]and same(net,xs,ys,100,obj["curve"][-1])
        for j,z in enumerate(fit["tape"],101):
            a1,a2,_=step(net,opt,xs[0],ys[0])
            assert z==dict(step=j,loss=a1,grad=a2,net=digest(net.state_dict()),optimizer=digest(opt.state_dict()))
        for j in SAVES[1:]:
            z=restore(d,cfg,net,opt,j)
            assert z["curve"]==fit["curve"][:1+j//25]and same(net,xs,ys,j,z["curve"][-1])
        verdict=assess(net,xs[2],ys[2],"reserved")
        score=c.measure(fit["curve"],verdict["reserved"])
        save(out,dict(config=cfg,original=sha(d/"fit.json"),result=score,stability=c.stability(fit['curve'],score),exam=verdict,replay=c.seal(fit["tape"]),
                      elapsed=time.monotonic()-t0))
        print("GROVER",i,a,score,c.stability(fit["curve"],score),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in sys.argv[3:]:
        i,a=spec.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
