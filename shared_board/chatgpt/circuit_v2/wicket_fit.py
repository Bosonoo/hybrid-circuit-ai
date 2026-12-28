"""WICKET. Same optimisation, terminal features and fixed storage as PIVOT."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wicket_cases as cases
from wicket_cases import c,pin,ARMS,FIRST,exam,course
import pivot_fit as base
from pivot_fit import (torch,F,m,ready,read,save,sha,digest,pack,checkpoint,reload,
    B,MAX,N,STEPS,DECK,Current,parent,observed,update,rows)
ROOT="v2wicket28"


def code():
    return {**base.code(),**{t:sha(Path(__file__).with_name(t+".py"))
             for t in ("wicket_fit","wicket_cases")}}


def init(i,arm):
    assert arm in ARMS
    return base.init(i,"cross_"+arm.split("_")[-1])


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
    batches=list(c.batches(i))
    assert len(batches)==STEPS and pin(exam())==DECK
    (old_ids,_),_=pack(lex,cases.prior.course(i,"cross"))
    histogram=old_ids.flatten().sort().values
    for mode in ("deal","weave"):
        words=course(i,mode)
        raw,ids,stamp=observed(cell,words,lex,pool)
        assert not set(v[0]for v in words)&set(t[2]for t in exam())
        assert torch.equal(ids.flatten().sort().values,histogram)
        for arm in (mode+"_line",mode+"_mix"):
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
                old=cell.read
                try:
                    cell.read=Current(old,model)
                    now=m.inspect(cell,x,z>=8,"split")
                    assert all(torch.equal(u,v)for u,v in zip(prior,now,strict=True))
                finally:cell.read=old
                for j in (1,2,3):update(model,opt,raw,batches[j-1],j)
                assert digest(model.state_dict())!=cfg["first"]
                print("WICKET",i,arm,"checked",cfg["examples"],flush=True)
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
                stamp0=update(model,opt,raw,batches[j-1],j)
                if not pre and j<=110:assert stamp0==prefix["history"][j-1]
                series.append(stamp0)
                if j in (100,STEPS):mark=checkpoint(root,cfg,series,model,opt)
            assert digest(raw)==cfg["observed"]and digest(cell.state_dict())==original["body"]
            assert digest(pool)==original["surface"]
            save(path,dict(cfg=cfg,history=series,mark=mark,seconds=time.monotonic()-t,
                           cumulative=time.monotonic()-start))
            print("WICKET",i,arm,stage,len(series),series[-1]["loss"],round(time.monotonic()-start,1),flush=True)
            guard(h,start)


def load(h,i,a,source):
    p=folder(h,i,a)
    x,y=[read(p/(part+".json"))for part in ("pre","fit")]
    cfg=y["cfg"]
    assert x["cfg"]==cfg and cfg["files"]==code()and cfg["input"]==source
    assert cfg["seed"]==i and cfg["arm"]==a and cfg["deck"]==DECK
    assert pin(course(i,a.split("_")[0]))==cfg["course"]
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
