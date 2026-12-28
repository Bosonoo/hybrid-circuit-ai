"""CUEPOST. Only the first five rows of the original THREADER command projection can change."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepost_cases as c
import switchplate_fit as fit
from switchplate_fit import torch,F,read,sha,pin,save,checkpoint,snapshot,fingerprint,STEPS

ROOT="v2cuepost28"
ARMS=("free","anchor")
DECK="40f77d05cf9a966e5f3d17fb22509573971ceb6527fdbfd0d41464b3ef7b3a39"


def code():
    return dict(parent=pin(fit.code()),cases=sha(Path(c.__file__)),fit=sha(Path(__file__)),
        extra=sha(Path(c.extra.__file__)),old=sha(Path(c.earlier.__file__)))


def place(h,i,a):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("before",*ARMS)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def limited(net):
    fc=net.command
    assert fc.in_features==96 and fc.out_features==6 and net.kind=="rc"
    m=torch.nn.Linear(96,5,device="cpu")
    with torch.no_grad():
        m.weight.copy_(fc.weight[:5].cpu())
        m.bias.copy_(fc.bias[:5].cpu())
    return m


def unchanged(net):
    return fingerprint({k:(v[5:]if k.startswith("command.")else v)for k,v in net.state_dict().items()})


@torch.no_grad()
def collect(s,i,net):
    records=[u for k in range(1,STEPS+1)for u in c.course(i,k)]
    assert len(records)==8960
    def capture(m,args):features.append(args[0])
    features=[];old=[]
    hook=net.command.register_forward_pre_hook(capture)
    try:
        for k in range(0,len(records),128):
            x,_,v=s.lines([z[0]for z in records[k:k+128]])
            former,_=net(x,v)
            old.append(former)
    finally:hook.remove()
    y=torch.tensor([z[1]for z in records])
    assert (y+1).bincount().tolist()==[6400,1280,320,960]
    x=torch.cat(features)
    base=torch.cat(old)
    assert x.shape==(8960,96)
    assert torch.allclose(limited(net)(x),base,atol=5e-6,rtol=5e-6)
    return (x,y,base),pin(records)


@torch.no_grad()
def measure(model,pack):
    x,y,ref=pack
    choice=model(x).argmax(1)
    return [int(((choice!=a)&(y==a)).sum())for a in (2,0,1)]+[int(((choice!=ref.argmax(1))&(y<0)).sum())]


def train(h,i,a,phase,net,supply,mark,pack):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("pre","fit")and a in ARMS
    early=phase=="pre"
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    path=d/(phase+".json")
    model=limited(net)
    cfg=dict(i=i,arm=a,code=code(),source=supply,start=fingerprint(model.state_dict()),
             old=unchanged(net),engine=str(torch.__version__),features=fingerprint(pack),
             before=measure(model,pack),lessons=mark,steps=STEPS,anchor=.1 if a=="anchor"else 0.,
             lr=.05,adjust=sum(p.numel()for p in model.parameters()),deck=DECK)
    assert cfg["adjust"]==485 and cfg["source"]["threader"]==fingerprint(net.state_dict())
    if path.exists():
        doc=read(path)
        assert doc["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,doc["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["records"])==110
        v=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(v["net"],strict=True)
        opt.load_state_dict(v["opt"])
        log=pre["records"][:100]
        assert v["log"]==pin(log)
    x,y,base=pack
    active=y>=0
    mentor=base[~active]
    weight=1./y[active].bincount().float()
    for k in range(len(log)+1,111 if early else STEPS+1):
        opt.zero_grad(set_to_none=True)
        all_scores=model(x)
        anchor=(all_scores[~active]-mentor).square().mean()
        cross=F.cross_entropy(all_scores[active],y[active],weight=F.pad(weight,(0,2)))
        loss=cross+cfg["anchor"]*anchor
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        assert torch.isfinite(loss)
        opt.step()
        entry=dict(j=k,cost=float(loss.detach()),primary=float(cross.detach()),
                   drift=float(anchor.detach()),norm=float(norm))
        if k==1 or 100<=k<=110 or k%80==0:
            entry.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                miss=measure(model,pack))
            guard(h,t)
        if not early and k<=110:assert entry==pre["records"][k-1]
        log.append(entry)
        if k in (100,STEPS):
            saved=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    elapsed=time.monotonic()-t
    guard(h,t)
    assert cfg["old"]==unchanged(net) and cfg["source"]["threader"]==fingerprint(net.state_dict())
    save(path,dict(cfg=cfg,records=log,replay=0 if early else 10,seconds=elapsed,mark=saved))
    print("CUEPOST",i,a,phase,cfg["before"],log[-1]["miss"],round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=(read(d/f"{p}.json")for p in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"] and cfg["deck"]==DECK and cfg["i"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert end["replay"]==10 and cfg["steps"]==STEPS and cfg["adjust"]==485
    assert pre["records"]==end["records"][:110]and len(end["records"])==STEPS
    for entry,k in ((pre,100),(end,STEPS)):
        v=checkpoint(d,k,cfg,entry["mark"])
        assert v["log"]==pin(entry["records"][:k])and fingerprint(v["net"])==entry["records"][k-1]["model"]
    return v["net"],end


@torch.no_grad()
def apply(h,i,a,net):
    params,r=load(h,i,a)
    cfg=r["cfg"]
    assert fingerprint(net.state_dict())==cfg["source"]["threader"]
    assert fingerprint(limited(net).state_dict())==cfg["start"]
    for name,v in net.command.named_parameters():
        v[:5].copy_(params[name])
    assert unchanged(net)==cfg["old"]
    assert fingerprint(limited(net).state_dict())==fingerprint(params)
    assert not any(p.requires_grad for p in net.parameters())
    return r


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.audit()==DECK
    for tag in sys.argv[4:]:
        i=int(tag)
        t=time.monotonic()
        guard(h,t)
        _,net,s,data=fit.source(h,out,i)
        assert c.c.course(i)==fit.PINS[i-1]
        pack,mark=collect(s,i,net)
        guard(h,t)
        print("CUEPOST",i,"current digest",mark,"seconds",round(time.monotonic()-t,2),flush=True)
        for arm in ARMS:train(h,i,arm,sys.argv[3],net,data,mark,pack)
