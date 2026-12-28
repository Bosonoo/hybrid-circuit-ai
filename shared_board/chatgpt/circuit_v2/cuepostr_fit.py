"""CUEPOSTR. Refit the same five decisions on balanced and unbalanced instruction orders."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepostr_cases as c
import cuepost_fit as prior
from cuepost_fit import (fit,torch,F,read,sha,pin,save,checkpoint,snapshot,fingerprint,STEPS,
                         limited,unchanged,measure)

ROOT="v2cuepostr28"
ARMS=c.VARIANTS
DECK="81909ff5b2d4b961c0d66973b75dddefd7872128bd1997c9c8ed9c4d6aeb7370"
PINS=(("797ad21d1437f47e7fc5275b8d3fe9d5f85a6ebbd6de30947d9ee33a16676177","2b6ad3fd3d6b5f7b8bf33475e30fb7bb1c33e3a513bd0ab751e47c1bb53b0c3c"),
      ("9de157627d9a4c18bc06a6992f4dc86c0e2390dac3a6422ddfed825beb5a3376","800cca0a669b3c2325c2f5e44af04c361394f7679656ed77ec8db218b7ed4821"),
      ("0dbc9808733a76413e21967900e26b779a086f2493dfa65e287d9ffd79d6b443","59b5e840a8d2c9c98eb7059f90d97cc70727c0b97880af4c1022e963f93a1f0a"))


def code():
    return dict(parent=pin(prior.code()),cases=sha(Path(c.__file__)),fit=sha(Path(__file__)))


def place(h,i,a):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("before",*ARMS)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((q/".git").exists()for q in d.parents)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


@torch.no_grad()
def collect(s,net,records):
    assert len(records)==14080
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
    assert (y+1).bincount().tolist()==[6400,3200,1600,2880]
    x=torch.cat(features)
    base=torch.cat(old)
    assert x.shape==(14080,96)
    assert torch.allclose(limited(net)(x),base,atol=5e-6,rtol=5e-6)
    return (x,y,base),pin(records)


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
             before=measure(model,pack),lessons=mark,steps=STEPS,anchor=.1,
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
    print("CUEPOSTR",i,a,phase,cfg["before"],log[-1]["miss"],round(elapsed,2),flush=True)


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
        arms=c.lessons(i)
        assert tuple(pin(arms[a])for a in ARMS)==PINS[i-1]
        for a in ARMS:
            pack,mark=collect(s,net,arms[a])
            guard(h,t)
            train(h,i,a,sys.argv[3],net,data,mark,pack)
