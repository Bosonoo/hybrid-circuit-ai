"""PLACARD. Practice the permission and location of a read. No evaluation case is used to select an update."""
from pathlib import Path
import sys,time,shutil,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recast_run as old
import placard_cases as cases
from recast_run import fit,torch,fingerprint,sha,read,save,pin
from switchplate_fit import checkpoint,snapshot,STEPS
from placard_cases import ARMS
from torch.nn import functional as F

ROOT="v2placard28"
DECK="685ddd1f42920821d1d44fc3f994063fc7568f689418f86d7b68916e6c9faf86"
PINS=(
 ("85c4c84acd58f43d786736afa9b028d0af02782ff90a7d169f650632253592de","d2de91fb43e6e66d0ee01ff3b462717733622e7e3e489afcb32e2d6f34ceab1e"),
 ("96cd03f79d0084c19d03f3af6a4ff5603752d550ac15136626470109a0a831cf","30e97366a9c96e43b8d6b713a565dcaa9f90e11eb7a1165f86d6e4a0eda08414"),
 ("375633622487cb917cd4ef4c1ca2c2691d51429b43a6baa319bb549370ed55ef","8afa74b87bca0780807d96c81d583bd1f574425d5dceb903254b664bc7179bf7"))


def code():
    return dict(base=pin(old.code()),earlier=sha(Path(cases.base.__file__)),lesson=sha(Path(cases.__file__)),
                split=sha(Path(__file__).with_name("sparekeyr_cases.py")),fit=sha(Path(__file__)))


def place(h,i,a):
    p=h/ROOT/str(i)/a
    assert a in ("actual",*ARMS)and i in (1,2,3)
    assert p==p.resolve()and h.is_dir()and not any((x/".git").exists()for x in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def locked(model,arm):
    return fingerprint({k:v for k,v in model.state_dict().items()if arm.startswith("head_")and k.startswith(("local.","mix."))})


def step(model,opt,data,guide):
    seen,tag,site,focus,edge=data
    t=edge.size(1)
    opt.zero_grad(set_to_none=True)
    route,start,links,support,_=model(seen)
    ask=site>=0
    case=F.cross_entropy(route,tag,reduction="none")
    usual=tag==0
    express=(case[usual].mean()+case[~usual].mean())*.5
    goal=-support[ask,site[ask]].clamp_min(1.e-12).log()
    target=goal.mean()if len(goal)else goal.sum()
    cue=focus>=0
    local=F.cross_entropy(start[cue],focus[cue],reduction="sum")/cue.sum().clamp_min(1)
    where=seen[2]
    deposits=edge< t
    true=deposits&where
    ignored=~deposits&where
    log=F.cross_entropy(links.transpose(1,2),edge,reduction="none")
    write=.5*(log[true].mean()+log[ignored].mean())
    loss=express+target+float(guide)*.5*(local+write)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),n=len(tag),open=int(route.argmax(1).eq(tag).sum()),
             cues=int(cue.sum()),valid=int(where.sum()),pad=where.numel(),live=int(ask.sum()),posted=int(true.sum()),
             query=int((start.argmax(1)==focus).sum()),linked=int((links.argmax(2)==edge)[true].sum()),
             choice=int((support.argmax(1)==site).sum()),seen=float(target.detach()))


def train(h,i,arm,phase,s,base,meta,course,t):
    assert arm in ARMS and phase in ("pre","fit")
    begin=time.monotonic()
    early=phase=="pre"
    d=place(h,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    target=d/(phase+".json")
    model=copy.deepcopy(base).train()
    which,mode=arm.split("_")
    model.requires_grad_(True)
    bottom=[*model.local.parameters(),*model.mix.parameters()]
    head=[*model.posts.parameters(),model.gap,*model.open.parameters()]
    assert sum(p.numel()for p in head)==1099 and len(list(model.parameters()))==len(bottom+head)
    groups=[dict(params=head,lr=.003)]
    if which=="head":
        for p in bottom:p.requires_grad_(False)
    else:groups.append(dict(params=bottom,lr=.0003))
    part=[p for p in model.parameters()if p.requires_grad]
    cfg=dict(i=i,arm=arm,start=fingerprint(model.state_dict()),locked=locked(model,arm),adjust=sum(p.numel()for p in part),
             course=course,steps=STEPS,deck=DECK,lr=[p["lr"]for p in groups],source=meta,engine=str(torch.__version__),code=code())
    assert cfg["start"]==meta["reader"]
    opt=torch.optim.Adam(groups,foreach=False)
    if target.exists():
        previous=read(target)
        assert previous["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,previous["mark"])
        return
    log=[]
    if not early:
        first=read(d/"pre.json")
        assert first["cfg"]==cfg and len(first["rows"])==110
        chk=checkpoint(d,100,cfg,first["mark"])
        model.load_state_dict(chk["net"],strict=True)
        opt.load_state_dict(chk["opt"])
        log=first["rows"][:100]
        assert pin(log)==chk["log"]
    for j in range(len(log)+1,111 if early else STEPS+1):
        batch=cases.sample(i,j)[mode]
        inputs=fit.make(s,batch)
        if j==1:
            with torch.no_grad():
                x=base(inputs[0])
                y=model(inputs[0])
                assert all(torch.equal(u,v)for u,v in zip(x,y,strict=True))
        row=step(model,opt,inputs,True)
        row.update(j=j,examples=pin(batch))
        if j in (1,STEPS)or 100<=j<=110 or not j%80:
            assert all(v.grad is None for v in model.parameters()if not v.requires_grad)
            assert all(v.grad is not None and v.grad.isfinite().all()for v in part)
            assert locked(model,arm)==cfg["locked"]
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       active=[int(torch.count_nonzero(v.grad))for v in part])
            if j==1:assert min(row["active"])>0 and row["model"]!=cfg["start"]
            guard(h,t)
        if not early and j<=110:assert row==first["rows"][j-1]
        log.append(row)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,log=pin(log),net=model.state_dict(),opt=opt.state_dict()))
    if not early:
        assert cases.hashset(v["examples"]for v in log)==course
        assert sum(v["live"]for v in log)==3360 and sum(v["cues"]for v in log)==4480
    guard(h,t)
    save(target,dict(cfg=cfg,rows=log,mark=mark,replay=0 if early else 10,seconds=time.monotonic()-begin))
    print("PLACARD",i,arm,phase,len(log),sum(v["choice"]for v in log[-80:]),round(time.monotonic()-begin,2),flush=True)


def load(h,i,arm,base,device="cpu"):
    d=place(h,i,arm)
    first,end=(read(d/(x+".json"))for x in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==first["cfg"]and cfg["code"]==code()and cfg["i"]==i and cfg["arm"]==arm
    assert cfg["start"]==fingerprint(base.state_dict())and cfg["locked"]==locked(base,arm)
    assert cfg["steps"]==len(end["rows"])==STEPS and end["replay"]==10
    assert first["rows"]==end["rows"][:110]and cases.hashset(v["examples"]for v in end["rows"])==cfg["course"]
    for v,k in ((first,100),(end,STEPS)):
        obj=checkpoint(d,k,cfg,v["mark"])
        assert obj["log"]==pin(v["rows"][:k])and fingerprint(obj["net"])==v["rows"][k-1]["model"]
    model=copy.deepcopy(base)
    model.load_state_dict(obj["net"],strict=True)
    assert locked(model,arm)==cfg["locked"]
    return model.eval().requires_grad_(False).to(device),end


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert cases.seal()==DECK
    for x in sys.argv[4:]:
        i=int(x)
        start=time.monotonic()
        guard(h,start)
        stack,meta=old.source(h,out,i)
        proofs,words,overlap=cases.verify(i)
        assert proofs==PINS[i-1]
        for arm in ARMS:
            key=proofs[int(arm.endswith("_range"))]
            train(h,i,arm,sys.argv[3],stack[2],stack[3],meta,key,time.monotonic())
        cases.sample.cache_clear()
        del stack
