"""HASP. Keep the frozen storage and course, change the timing of the read."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hasp_cases as cases
from hasp_cases import ARMS,MODES
from wicket_cases import c,pin,FIRST,exam,course
import pivot_fit as base
from pivot_fit import (torch,F,m,ready,read,save,sha,digest,pack,checkpoint,reload,
    B,MAX,N,STEPS,DECK,parent,observed,rows)
from buckle_cell import Pulse,Current
ROOT="v2hasp28"


def code():
    return {**base.code(),**{t:sha(Path(__file__).with_name(t+".py"))
             for t in ("hasp_fit","hasp_cases","buckle_cell","wicket_cases")}}


def init(i,arm):
    assert arm in ARMS
    torch.manual_seed(2847911+71*i)
    value=Pulse(arm.split("_")[0])
    return value,torch.optim.Adam(value.parameters(),lr=.01,foreach=False)


def update(value,opt,raw,draw,j,pool,kind,examples):
    ids,old,target=[v[draw]for v in raw]
    opt.zero_grad(set_to_none=True)
    out,_=value(F.embedding(ids,pool),ids>=8)
    logits=old+out[:,-1]
    if j==1:assert torch.equal(logits,old)
    loss=F.binary_cross_entropy_with_logits(logits,target)
    ids0=target.sum(1)==1
    # Pairs are deliberately first. Rehearsal probabilities may also sum to one.
    n=sum(t>=FIRST and bool(examples[t][1])for t in draw)//2
    assert n in (4,5)and ids0[:2*n].all()
    assert target[:2*n:2,0].min()==1 and target[1:2*n:2,1].min()==1
    margin=logits[:,0]-logits[:,1]
    correct=margin[:2*n:2]
    counter=margin[1:2*n:2]
    other=counter.roll(1,0)
    true_cost=F.softplus(6.-correct+counter).mean()
    other_cost=F.softplus(6.-correct+other).mean()
    identical=sum(examples[draw[2*k]][1:]==examples[draw[(2*k-1)%(2*n)]][1:][::-1]for k in range(n))
    use=other_cost if kind=='unpaired'else true_cost
    overall=loss+(.25 if kind!='base'else 0.)*use
    assert overall.isfinite()
    overall.backward()
    grad=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    if j in (1,2):
        assert value.last.weight.grad.abs().sum()>0
        assert bool(value.first.weight.grad.abs().sum()>0)==(j==2)
    opt.step()
    return dict(j=j,comparisons=n,matched=identical,total=round(1.e8*float(overall.detach())),
          direct=round(1.e8*float(true_cost.detach())),rotated=round(1.e8*float(other_cost.detach())),loss=round(1.e8*float(loss.detach())),norm=round(1.e8*float(grad)),
          exact=int((logits.gt(0.)==target.gt(.5)).all(1).sum()),
          net=digest(value.state_dict()),adam=digest(opt.state_dict()))


def guard(h,t):
    assert time.monotonic()-t<=3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def folder(h,i,a):
    assert i in (1,2,3)and a in ARMS
    p=h/ROOT/(a+str(i))
    assert p==p.resolve()and not any((v/".git").exists()for v in (p,*p.parents))
    return p


def train(h,out,i,stage):
    start=time.monotonic()
    guard(h,start)
    cell,lex,pool,original=parent(h,out,i)
    batches=list(cases.batches(i))
    assert len(batches)==STEPS and pin(exam())==DECK
    (old_ids,_),_=pack(lex,course(i,"deal"))
    histogram=old_ids.flatten().sort().values
    for mode in ("sum","bind"):
        words=course(i,"weave")
        (_,old,target),ids,stamp=observed(cell,words,lex,pool)
        raw=(ids,old,target)
        assert not set(v[0]for v in words)&set(t[2]for t in exam())
        assert torch.equal(ids.flatten().sort().values,histogram)
        for name in MODES:
            arm=mode+"_"+name
            t=time.monotonic()
            root=folder(h,i,arm)
            root.mkdir(exist_ok=True,parents=True)
            model,opt=init(i,arm)
            cfg=dict(seed=i,arm=arm,start=2847911+71*i,first=digest(model.state_dict()),rate=10000,
              input=original,course=pin(words),tape=stamp,observed=digest(raw),order=pin(batches),
              total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),vocabulary=digest(histogram),
              deck=DECK,files=code(),version=str(torch.__version__))
            if stage=="check":
                z=ids[FIRST:FIRST+B]
                x=F.embedding(z,pool)
                prior=m.inspect(cell,x,z>=8,"split")
                now=m.inspect(Current(cell,model),x,z>=8,"split")
                assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j,pool,name,words)
                assert digest(model.state_dict())!=cfg["first"]
                print("HASP",i,arm,"checked",cfg["examples"],flush=True)
                continue
            pre=stage=="pre"
            path=root/(stage+".json")
            if path.exists():
                data=read(path)
                assert data["cfg"]==cfg
                reload(root,cfg,data)
                continue
            if pre:series=[]
            else:
                prefix=read(root/"pre.json")
                x=reload(root,cfg,prefix)
                assert x["step"]==100 and len(prefix["history"])==110
                model.load_state_dict(x["net"])
                opt.load_state_dict(x["opt"])
                torch.set_rng_state(x["rng"])
                series=prefix["history"][:100]
            for j in range(len(series)+1,(110 if pre else STEPS)+1):
                stamp0=update(model,opt,raw,batches[j-1],j,pool,name,words)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==original["body"]
            assert digest(pool)==original["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("HASP",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
            guard(h,start)


def load(h,i,a,source):
    p=folder(h,i,a)
    x,y=[read(p/(part+".json"))for part in ("pre","fit")]
    cfg=y["cfg"]
    assert x["cfg"]==cfg and cfg["files"]==code()and cfg["input"]==source
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==DECK
    assert pin(course(i,"weave"))==cfg["course"]
    assert x["history"]==y["history"][:110]and len(y["history"])==STEPS
    assert reload(p,cfg,x)["step"]==100
    end=reload(p,cfg,y)
    assert end["step"]==STEPS
    add,_=init(i,a)
    assert digest(add.state_dict())==cfg["first"]
    add.load_state_dict(end["net"])
    return add.requires_grad_(False).eval(),x,y


if __name__=="__main__":
    ready()
    stage=sys.argv[3]
    assert stage in ("check","pre","fit")
    if stage=="check":cases.audit()
    for arg in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),stage)
