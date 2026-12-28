"""SPOTLIGHTR. Single-thread causal supervision on the fixed 52M input connections."""
import sys,shutil,time,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotlightr_cases as c
import spotlightr_cell as m
import libretto_run as upstream
from spotlightr_cell import torch,Filter,PARAMS,F
from spotlightr_cases import ARMS,STEPS,N,MAX,B,pin
from grover_run import save,read,sha,digest
from book_cell import norm

LR=.002
DECK="0370a49ed69f207f79b3bc3b0b6780d58e32c4f33b5f9f5c4a3caa6800d1d881"
HELD="ad9fd629d03182c7e632c72fb8ce1568864f204cba196db1fd1bb241b55ef4cd"


def code():
    return {**upstream.scripts(),**{k:sha(Path(__file__).with_name(k+".py")) for k in
          ("spotlight_cell","spotlight_cases","spotlight_audit","spotlightr_cell","spotlightr_cases","spotlightr_fit","spotlightr_audit","grover_run")}}


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    dest=h/"v2spotlightr28"/(a+str(i))
    assert dest==dest.resolve()and not any((p/".git").exists()for p in (dest,*dest.parents))
    return dest


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/"v2spotlightr28").rglob("*")if p.is_file())<2**30


@torch.no_grad()
def surface(h,out,i):
    # Validates the original parent, model, evaluation replay and TOKENIZER receipts.
    goal,weight,lex,proof,z=upstream.load(h,out,i,"before")
    values=goal.contacts(norm(weight.detach()*math.sqrt(640.))).float().tanh()
    assert values.shape==(4096,128)and values.abs().max()<=1.
    info=dict(model=z["model"],surface=digest(values),projection=digest(goal.contacts.weight),
              lexicon=digest(weight),receipt=z["exam"])
    return lex,values,info


def pack(lex,records):
    allrows=[c.pack(lex,*q)for q in records]
    def pad(z):return [*z,*([0]*(MAX-len(z)))]
    tokens=torch.tensor([pad(x)for x,y in allrows])
    target=torch.tensor([pad(y)for x,y in allrows])
    assert (tokens[target>0]>=8).all()and target.shape==tokens.shape==(len(records),MAX)
    return (tokens,target),pin(allrows)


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
    x,y=slots
    token=x[draw]
    live=token>=8
    opt.zero_grad(set_to_none=True)
    cost,w=m.feedback(model,F.embedding(token,pool),live,y[draw],mode)
    assert cost.isfinite()
    cost.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(j=step,loss=round(float(cost.detach())*1.e8),norm=round(float(grad)*1.e8),
        pieces=int(live.sum()),yes=int((y[draw]==1).sum()),
        hits=int(((w>=.5)&(y[draw]==1)).sum()),wrong=int(((w>=.5)&(y[draw]!=1)).sum()),
        net=digest(model.state_dict()),adam=digest(opt.state_dict()))


def checkpoint(d,cfg,records,model,opt):
    p=d/("step"+str(len(records))+".pt")
    packet=dict(net=model.state_dict(),opt=opt.state_dict(),step=len(records),settings=pin(cfg),
                history=pin(records),rng=torch.get_rng_state())
    if p.exists():assert digest(torch.load(p,map_location="cpu",weights_only=True))==digest(packet)
    else:save(p,packet)
    return dict(step=len(records),hash=sha(p),digest=digest(packet))


def reload(d,cfg,r):
    n=r["mark"]["step"]
    p=d/("step"+str(n)+".pt")
    assert r["cfg"]==cfg and sha(p)==r["mark"]["hash"]
    v=torch.load(p,map_location="cpu",weights_only=True)
    assert v["step"]==n and digest(v)==r["mark"]["digest"]
    assert pin(cfg)==v["settings"]and v["history"]==pin(r["history"][:n])
    assert digest(v["net"])==r["history"][n-1]["net"]and digest(v["opt"])==r["history"][n-1]["adam"]
    return v


def learn(home,i,a,phase,inputs,profile,lex):
    start=time.monotonic()
    course,mode=a.split("_")
    q=c.curriculum(i,course)
    slots,keys=pack(lex,q)
    ordered=list(c.batches(i))
    assert len(ordered)==STEPS
    model,opt=init(i)
    cfg=config(i,a,model,profile,ordered,q,keys,slots[0])
    d=folder(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    if phase=="check":
        for n in (1,269,1024):
            r=update(model,opt,slots,inputs,ordered[n-1],mode,n)
            assert r["norm"]>0 and r["net"]!=cfg["first"]
        print("SPOTLIGHTR",i,a,"checked",cfg["examples"][:10],cfg["pieces"],flush=True)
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
    print("SPOTLIGHTR",i,a,phase,len(history),step["loss"],step["net"][:12],round(time.monotonic()-start,2),flush=True)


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


def ready():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


if __name__=="__main__":
    ready()
    assert sys.argv[3]in ("check","pre","fit")
    for i in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
