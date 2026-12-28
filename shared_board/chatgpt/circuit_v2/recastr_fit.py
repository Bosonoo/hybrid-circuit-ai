"""RECASTR. Practice on positions and link selection while leaving the decision to read frozen."""
from pathlib import Path
import sys,time,shutil,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import recast_run as old
import recastr_cases as cases
from recast_run import fit,torch,fingerprint,sha,read,save,pin
from switchplate_fit import checkpoint,snapshot,STEPS
from recastr_cases import ARMS

ROOT="v2recastr28"
PINS=(
 ("fad1c933fcc0ae5dc6fedb07280fbfdf66bef9d9ed8c4a682927bfbd920fd3c9","2ee0b3b78b63150d21924717e42f6083d6fa1b2cc0531d56e99cb1681cebf46e"),
 ("1c312a5109c148a1ac079303423b6ad4797e2411d32034a4d7bfabcc6230f572","af007ad87d6b3c34f3751639a87ec3776f445970a5424ad94789a6f5142e5413"),
 ("5019f6100c7bd21bb65c4364deed234d92a06f492c1e1a304c82dcdf8ddf9eb3","40434107f4e5dfa36e2e0b6d6e85165a0e2b24834b6c43071a844f67d5fd53c0"))


def code():
    return dict(base=pin(old.code()),lesson=sha(Path(cases.__file__)),
                split=sha(Path(__file__).with_name("sparekeyr_cases.py")),fit=sha(Path(__file__)))


def place(h,i,a):
    p=h/ROOT/str(i)/a
    assert a in ("actual",*ARMS)and i in (1,2,3)
    assert p==p.resolve()and h.is_dir()and not any((x/".git").exists()for x in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<1500 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<512*2**20


def locked(model):
    return fingerprint({k:v for k,v in model.state_dict().items()if k not in ("posts.weight","posts.bias","gap")})


def train(h,i,arm,phase,s,base,meta,course,t):
    assert arm in ARMS and phase in ("pre","fit")
    begin=time.monotonic()
    early=phase=="pre"
    d=place(h,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    target=d/(phase+".json")
    model=copy.deepcopy(base).train()
    model.requires_grad_(False)
    model.posts.requires_grad_(True)
    model.gap.requires_grad_(True)
    part=[p for p in model.parameters()if p.requires_grad]
    assert sum(p.numel()for p in part)==904 and len(part)==3
    cfg=dict(i=i,arm=arm,start=fingerprint(model.state_dict()),locked=locked(model),adjust=904,
             course=course,steps=STEPS,deck=old.DECK,lr=.003,source=meta,engine=str(torch.__version__),code=code())
    assert cfg["start"]==meta["reader"]
    opt=torch.optim.Adam(part,lr=cfg["lr"],foreach=False)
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
        batch=cases.sample(i,j)[arm]
        inputs=fit.make(s,batch)
        if j==1:
            with torch.no_grad():
                x=base(inputs[0])
                y=model(inputs[0])
                assert all(torch.equal(u,v)for u,v in zip(x,y,strict=True))
        row=fit.step(model,opt,inputs,True)
        row.update(j=j,examples=pin(batch))
        if j in (1,STEPS)or 100<=j<=110 or not j%80:
            assert all(v.grad is None for v in model.parameters()if not v.requires_grad)
            assert all(v.grad is not None and v.grad.isfinite().all()for v in part)
            assert locked(model)==cfg["locked"]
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
        assert sum(v["live"]for v in log)==2240
    guard(h,t)
    save(target,dict(cfg=cfg,rows=log,mark=mark,replay=0 if early else 10,seconds=time.monotonic()-begin))
    print("RECASTR",i,arm,phase,len(log),sum(v["choice"]for v in log[-80:]),round(time.monotonic()-begin,2),flush=True)


def load(h,i,arm,base,device="cpu"):
    d=place(h,i,arm)
    first,end=(read(d/(x+".json"))for x in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==first["cfg"]and cfg["code"]==code()and cfg["i"]==i and cfg["arm"]==arm
    assert cfg["start"]==fingerprint(base.state_dict())and cfg["locked"]==locked(base)
    assert cfg["steps"]==len(end["rows"])==STEPS and end["replay"]==10
    assert first["rows"]==end["rows"][:110]and cases.hashset(v["examples"]for v in end["rows"])==cfg["course"]
    for v,k in ((first,100),(end,STEPS)):
        obj=checkpoint(d,k,cfg,v["mark"])
        assert obj["log"]==pin(v["rows"][:k])and fingerprint(obj["net"])==v["rows"][k-1]["model"]
    model=copy.deepcopy(base)
    model.load_state_dict(obj["net"],strict=True)
    assert locked(model)==cfg["locked"]
    return model.eval().requires_grad_(False).to(device),end


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert cases.held.verify()==old.DECK
    for x in sys.argv[4:]:
        i=int(x)
        start=time.monotonic()
        guard(h,start)
        stack,meta=old.source(h,out,i)
        digests,_=cases.verify(i)
        assert digests==[fit.PINS[i-1][1],*PINS[i-1]]
        for arm,proof in zip(ARMS,digests,strict=True):train(h,i,arm,sys.argv[3],stack[2],stack[3],meta,proof,start)
        cases.sample.cache_clear()
        del stack
