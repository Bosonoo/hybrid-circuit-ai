"""HANGTAGR. Refit outgoing site votes on the earlier balanced directive courses."""
from pathlib import Path
import sys,time,shutil,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtagr_cases as cases
import hangtag_run as base
from switchplate_fit import (c,cell,torch,pin,save,snapshot,checkpoint,read,sha,rows,
               STEPS,DECK,world,Contact,make,step,fingerprint,source,setup)
ROOT="v2hangtagr28"
TOTAL=891
ARMS=("positive","relative")
PINS=("409290883a068b7581b7a661c1beaacb7733e62d66822d818432a2399dd395ef",
      "a02d7268231498ff101d3c60124d3c210e3b786ed9c2ed4c3363cf18ad1b840d",
      "494e23f3f9c1f8bd049cc507239e269eb87b46d7259eb7a6d6bb6700c8d7b415")


def code():
    return dict(previous=pin(base.code()),run=sha(Path(__file__)),cases=sha(Path(cases.__file__)))


class Practice(Contact):
    def forward(self,seen,mode="both"):
        route,start,links,support,current=super().forward(seen,mode)
        if self.condition=="relative":support=support/support.sum(1,True).clamp_min(1.e-8)
        return route,start,links,support,current


def fixed(model):
    return fingerprint({k:v for k,v in model.state_dict().items()if not k.startswith("posts.")})


def place(h,i,a=None):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in (None,*ARMS)
    p=h/ROOT/str(i)/(a or "")
    assert p.resolve()==p and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def check(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<512*2**20


def train(h,i,arm,phase,s,note,original,reference,course):
    assert arm in ARMS and phase in ("pre","fit")
    begin=time.monotonic()
    d=place(h,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    target=d/(phase+".json")
    torch.manual_seed(285371+i*4021)
    model=Practice()
    model.condition=arm
    model.load_state_dict(original.state_dict(),strict=True)
    model.requires_grad_(False)
    model.posts.requires_grad_(True)
    assert sum(p.numel()for p in model.parameters()if p.requires_grad)==TOTAL
    assert fixed(model)==fixed(original)and reference["cfg"]["source"]==note
    cfg=dict(i=i,arm=arm,first=fingerprint(model.state_dict()),origin=reference["mark"]["file"],
             frozen=fixed(model),practice=PINS[i-1],steps=STEPS,deck=DECK,lr=.003,extra=TOTAL,
             engine=str(torch.__version__),source=note,code=code())
    assert cfg["first"]==reference["rows"][-1]["model"]
    opt=torch.optim.Adam(model.posts.parameters(),lr=cfg["lr"],foreach=False)
    early=phase=="pre"
    if target.exists():
        old=read(target)
        assert old["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,old["mark"])
        return
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        u=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(u["net"],strict=True)
        opt.load_state_dict(u["opt"])
        log=pre["rows"][:100]
        assert pin(log)==u["log"]
    for j in range(len(log)+1,111 if early else STEPS+1):
        cases=course[j-1]
        result=step(model,opt,make(s,cases),True)
        result.update(j=j,examples=pin(cases))
        if j in (1,STEPS)or 100<=j<=110 or j%80==0:
            result.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            check(h,begin)
        if not early and j<=110:assert result==pre["rows"][j-1]
        log.append(result)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,log=pin(log),net=model.state_dict(),opt=opt.state_dict()))
    if not early:
        digest=hashlib.sha256("".join(z["examples"]for z in log).encode("ascii")).hexdigest()
        assert digest==cfg["practice"] and sum(v["live"]for v in log)==6080
    assert cfg["frozen"]==fixed(model)
    check(h,begin)
    elapsed=time.monotonic()-begin
    save(target,dict(cfg=cfg,mark=mark,rows=log,replay=0 if early else 10,seconds=elapsed))
    print("HANGTAGR",i,arm,phase,len(log),sum(v["choice"]for v in log[-80:]),
          sum(v["live"]for v in log[-80:]),round(elapsed,2),flush=True)


def load(h,i,a,device="cpu"):
    d=place(h,i,a)
    pre,end=(read(d/(q+".json"))for q in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["i"]==i and cfg["code"]==code()
    assert cfg["steps"]==STEPS and cfg["practice"]==PINS[i-1]
    assert cfg["extra"]==TOTAL and end["replay"]==10 and cfg["deck"]==DECK
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(pre["rows"])==110 and len(end["rows"])==STEPS and pre["rows"]==end["rows"][:110]
    for item,k in ((pre,100),(end,STEPS)):
        u=checkpoint(d,k,cfg,item["mark"])
        assert u["log"]==pin(item["rows"][:k])and fingerprint(u["net"])==item["rows"][k-1]["model"]
    model=Contact()
    model.load_state_dict(u["net"],strict=True)
    assert fixed(model)==cfg["frozen"]
    return model.eval().requires_grad_(False).to(device),end


if __name__=="__main__":
    setup()
    h,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    for tag in sys.argv[4:]:
        i=int(tag)
        check(h,time.monotonic())
        assert world.validate()==DECK
        _,__,s,note=source(h,out,i)
        f,z=base.fit.load(h,i,"guide")
        lesson,digest=cases.course(i)
        assert digest==PINS[i-1]
        print("HANGTAGR practice",i,digest[:12],flush=True)
        for arm in ARMS:train(h,i,arm,phase,s,note,f,z,lesson)
