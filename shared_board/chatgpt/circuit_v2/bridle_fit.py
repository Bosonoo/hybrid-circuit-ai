"""BRIDLE. Train applicability only. Do not update the paired correction or earlier reader."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridle_cases as cases
from bridle_cases import ARMS,MODES,OLD
import hasp_fit as paired
from hasp_fit import (torch,F,m,ready,read,save,sha,digest,pack,checkpoint,reload,c,pin,
    B,MAX,N,STEPS,DECK,parent,rows,exam,course,FIRST,Pulse,Current)
from bridle_cell import Admit
ROOT="v2bridle28"


def code():
    return {**paired.code(),**{t:sha(Path(__file__).with_name(t+".py"))
             for t in ("bridle_fit","bridle_cases","bridle_cell")}}


def init(i,arm,source):
    assert arm in ARMS
    torch.manual_seed(2819421+i)
    reader=Pulse("bind")
    reader.load_state_dict(source)
    model=Admit(reader,arm.split("_")[0])
    return model,torch.optim.Adam([model.w.weight,model.bias],lr=.01,foreach=False)


def update(value,opt,raw,draw,j,pool):
    ids,truth,target=[v[draw]for v in raw]
    opt.zero_grad(set_to_none=True)
    q=value.activity(F.embedding(ids,pool),ids>=8,value.initial(len(ids))[:,-1:].contiguous())
    logits=q[:,-1,0]+value.bias
    loss=F.binary_cross_entropy_with_logits(logits,target)
    assert loss.isfinite() and (j>1 or torch.count_nonzero(logits)==0)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
    assert all(t.grad is None for t in value.reader.parameters())
    if j==1:assert value.w.weight.grad.abs().sum()>0
    opt.step()
    yes=logits.gt(0.)
    return dict(j=j,loss=round(1.e8*float(loss.detach())),norm=round(1.e8*float(grad)),
          active=int(truth.sum()),positive=int(target.sum()),enabled=int(yes.sum()),
          exact=int((yes==target.bool()).sum()),correct=int((yes==truth.bool()).sum()),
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
    extra,_,used=paired.load(h,i,OLD,original)
    base,=[z for z in rows("fits","hasp")if z["seed"]==i and z["arm"]==OLD]
    anchor=digest(extra.state_dict())
    assert base["last"]==anchor and base["final"]==used["mark"]["hash"]
    words=course(i,"weave")
    (ids,_),stamp=pack(lex,words)
    assert stamp==base["tape"]
    histogram=ids.flatten().sort().values
    truth=torch.tensor(cases.target(i,False),dtype=torch.float32)
    for mode in cases.RATES:
        for name in MODES:
            arm=mode+"_"+name
            t=time.monotonic()
            root=folder(h,i,arm)
            root.mkdir(exist_ok=True,parents=True)
            model,opt=init(i,arm,extra.state_dict())
            target=cases.target(i,name=="shuffle")
            raw=(ids,truth,torch.tensor(target,dtype=torch.float32))
            cfg=dict(seed=i,arm=arm,start=2819421+i,first=digest(model.state_dict()),rate=10000,
              input=original,course=pin(words),tape=stamp,observed=digest(raw),order=pin(batches),
              total=N,steps=STEPS,batch=B,examples=int((ids>=8).sum()),vocabulary=digest(histogram),
              labels=pin(target),paired=anchor,decay=round(1000*model.h),
              deck=DECK,files=code(),version=str(torch.__version__))
            if stage=="check":
                z=ids[FIRST:FIRST+B]
                x=F.embedding(z,pool)
                prior=m.inspect(Current(cell,extra),x,z>=8,"split")
                now=m.inspect(Current(cell,model),x,z>=8,"split")
                assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j,pool)
                assert digest(model.reader.state_dict())==anchor
                assert digest(model.state_dict())!=cfg["first"]
                print("BRIDLE",i,arm,"checked",cfg["examples"],flush=True)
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
                stamp0=update(model,opt,raw,batches[j-1],j,pool)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(model.reader.state_dict())==anchor
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==original["body"]
            assert digest(pool)==original["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("BRIDLE",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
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
    weights={k[7:]:t for k,t in end["net"].items()if k.startswith("reader.")}
    assert digest(weights)==cfg["paired"]
    add,_=init(i,a,weights)
    assert digest(add.state_dict())==cfg["first"]
    add.load_state_dict(end["net"])
    return add.requires_grad_(False).eval(),x,y


if __name__=="__main__":
    ready()
    stage=sys.argv[3]
    assert stage in ("check","pre","fit")
    if stage=="check":cases.audit()
    for arg in sys.argv[4:]:train(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),stage)
