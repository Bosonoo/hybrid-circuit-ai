"""FULLSPAN. Separate learning signals on the original TWINLAMP exposure."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlightr_fit as parent
import twinlamp_cases as c
import twinlamp_cell as m
from twinlamp_cases import STEPS,MAX,N,B,pin
from fullspan_loss import ARMS,lessons,objective
from twinlamp_cell import PARAMS,Filter,torch,F
from spotlightr_fit import sha,digest,save,read,LR,ready,checkpoint,reload,pack,surface

DECK="eb7a536c8cb581805a981faec537cd06f834b6d260fccd9d4eda544f378489f7"
HELD="4f5745641247cb7cbbc0c93fc93929ab3ec2484ee96009d6d839043ce0625de3"


def code():
    return {**parent.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
        ("twinlampr_loss","twinlamp_fit","twinlamp_audit","twinlamp_cases","twinlamp_cell","staystitch_loss","fullspan_fit","fullspan_loss")}}


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    dest=h/"v2fullspan28"/(a+str(i))
    assert dest==dest.resolve()and not any((p/".git").exists()for p in (dest,*dest.parents))
    return dest


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/"v2fullspan28").rglob("*")if p.is_file())<2**30


def init(i):
    torch.manual_seed(7539843+19*i)
    model=Filter()
    return model,torch.optim.Adam(model.parameters(),lr=LR,foreach=False)


def config(i,a,model,info,ordered,q,keys,x):
    return dict(arm=a,seed=i,start=7539843+19*i,lr=LR,steps=STEPS,clip=1,parameters=PARAMS,
        total=N,size=B,slots=MAX,pieces=int((x>0).sum()),deck=DECK,order=pin(ordered),
        examples=pin(q),distinct=len(set(v[0]for v in q)),tokens=keys,input=info,code=code(),
        first=digest(model.state_dict()),version=str(torch.__version__))


def update(model,opt,slots,pool,draw,mode,step):
    x,y,guide=slots
    token=x[draw]
    live=token>=8
    opt.zero_grad(set_to_none=True)
    cost,w,terms=objective(model,F.embedding(token,pool),live,y[draw],guide[draw],mode)
    assert cost.isfinite()
    cost.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    stats={k:round(float(v.detach())*1.e8) if torch.is_tensor(v)else v for k,v in terms.items()}
    return dict(j=step,**stats,loss=round(float(cost.detach())*1.e8),norm=round(float(grad)*1.e8),
        pieces=int(live.sum()),yes=int((y[draw]==1).sum()),
        hits=int(((w>=.5)&(y[draw]==1)).sum()),wrong=int(((w>=.5)&(y[draw]!=1)).sum()),
        net=digest(model.state_dict()),adam=digest(opt.state_dict()))


def learn(home,i,a,phase,inputs,profile,lex):
    start=time.monotonic()
    mode=a
    q=c.curriculum(i)
    slots,keys=pack(lex,q)
    slots=(*slots,lessons(i,q,slots[1]))
    assert len(q)==5760
    roles=slots[1][:4096]
    assert (int(roles.eq(1).any(1).sum()),int(roles.eq(2).any(1).sum()))==(3776,2176)
    assert not (roles.eq(2).any(1)&~roles.eq(1).any(1)).any()
    ordered=list(c.batches(i))
    assert len(ordered)==STEPS
    model,opt=init(i)
    cfg=config(i,a,model,profile,ordered,q,keys,slots[0])
    cfg.update(guide=digest(slots[2]),scale=500,signal=a)
    d=folder(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    if phase=="check":
        for n in (1,269,STEPS):
            r=update(model,opt,slots,inputs,ordered[n-1],mode,n)
            assert r["norm"]>0 and r["net"]!=cfg["first"]
        print("FULLSPAN",i,a,"checked",cfg["examples"][:10],cfg["pieces"],flush=True)
        return
    pre=phase=="pre"
    location=d/(phase+".json")
    if location.exists():
        r=read(location)
        reload(d,cfg,r)
        assert len(r["history"])==(110 if pre else STEPS)
        return
    if pre:
        history=[]
    else:
        prior=read(d/"pre.json")
        cp=reload(d,cfg,prior)
        assert cp["step"]==100
        model.load_state_dict(cp["net"])
        opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        history=prior["history"][:100]
    for n in range(len(history)+1,(110 if pre else STEPS)+1):
        step=update(model,opt,slots,inputs,ordered[n-1],mode,n)
        if not pre and n<=110:assert step==prior["history"][n-1]
        history.append(step)
        if n in (100,STEPS):mark=checkpoint(d,cfg,history,model,opt)
    assert digest(inputs)==profile["surface"]
    save(location,dict(cfg=cfg,history=history,mark=mark,seconds=time.monotonic()-start))
    print("FULLSPAN",i,a,phase,len(history),step["loss"],step["net"][:12],round(time.monotonic()-start,2),flush=True)


def load(h,i,a,profile):
    d=folder(h,i,a)
    x,y=[read(d/(k+".json"))for k in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["input"]==profile and cfg["code"]==code()
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==DECK
    assert x["history"]==y["history"][:110]and len(y["history"])==STEPS
    assert reload(d,cfg,x)["step"]==100
    final=reload(d,cfg,y)
    assert final["step"]==STEPS
    model,_=init(i)
    assert digest(model.state_dict())==cfg["first"]
    model.load_state_dict(final["net"])
    return model.eval().requires_grad_(False),x,y


def train(h,out,i,phase):
    start=time.monotonic()
    guard(h,start)
    assert pin(c.deck())==DECK
    lex,pool,profile=surface(h,out,i)
    for a in ARMS:
        learn(h,i,a,phase,pool,profile,lex)
        guard(h,start)


if __name__=="__main__":
    ready()
    assert sys.argv[3]in ("check","pre","fit")
    for i in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
