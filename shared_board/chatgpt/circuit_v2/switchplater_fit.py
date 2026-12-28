"""SWITCHPLATER. Recalibrate only the existing route. One fixed course, different weights."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_run as run
from switchplate_run import fit,c,cell,torch,read,sha,save,pin,fingerprint
from switchplate_fit import snapshot,checkpoint,F,STEPS

ROOT="v2switchplater28"
ARMS=("refit","balance")
LIMIT=512*2**20
N=8960


def code():return dict(source=pin(run.code()),edit=sha(Path(__file__)))


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ARMS
    p=h/ROOT/str(i)/a
    assert p==p.resolve()and not any((t/".git").exists()for t in p.parents)
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<LIMIT


def untouched(model):
    return fingerprint({k:v for k,v in model.state_dict().items()if not k.startswith("open.")})


def start(h,i):
    model,ref=fit.load(h,i,"guide")
    base=fit.place(h,i,"guide")
    recorded,=[r for r in fit.rows("runs","switchplate")if r["seed"]==i and r["course"]=="guide"]
    assert recorded["endpoint"]==fingerprint(model.state_dict())and recorded["checkpoint"]==ref["mark"]["file"]
    assert sha(base/"repeat.json")==recorded["repeat"]
    assert read(base/"exam.json")["stamp"]==recorded["exam"]
    return model,ref


@torch.no_grad()
def features(s,i,model):
    data=[];labels=[]
    def capture(m,x):data.append(x[0].clone())
    hook=model.open.register_forward_pre_hook(capture)
    try:
        for j in range(1,STEPS+1):
            seen,tag,*_=fit.make(s,c.sample(i,j,"guide"))
            z=model(seen)[0]
            assert len(data)==j and data[-1].shape==(14,64)and torch.isfinite(data[-1]).all()
            assert torch.equal(z,F.linear(data[-1],model.open.weight,model.open.bias))
            labels.append(tag)
    finally:hook.remove()
    x,y=torch.cat(data),torch.cat(labels)
    assert x.shape==(N,64)and y.bincount().tolist()==[6400,2240,320]
    return x,y


def measure(model,x,y):
    with torch.no_grad():
        z=model.open(x)
        pick=z.argmax(-1)
        return [int(((pick!=j)&y.eq(j)).sum())for j in range(3)]


def optimise(model,opt,x,y,w):
    opt.zero_grad(set_to_none=True)
    z=model.open(x)
    loss=F.cross_entropy(z,y,weight=w)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.open.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm))


def train(h,i,a,phase,features0,meta):
    assert phase in ("pre","fit")and a in ARMS
    begin=time.monotonic()
    guard(h,begin)
    d=place(h,i,a)
    d.mkdir(exist_ok=True,parents=True)
    model,ref=start(h,i)
    assert meta==ref["cfg"]["source"]
    frozen=untouched(model)
    x,y=features0
    # Equal loss mass for ordinary and game lines. Change only within-game weighting.
    w=torch.tensor([1.,2.5,2.5]if a=="refit"else[1.,3200/2240,10.])
    assert abs(float(w[y].sum())-12800)<.1
    first=fingerprint(model.state_dict())
    model.open.requires_grad_(True)
    assert sum(p.numel()for p in model.parameters()if p.requires_grad)==195
    assert first==fingerprint(model.state_dict())
    cfg=dict(i=i,arm=a,steps=STEPS,code=code(),origin=ref["mark"]["file"],start=first,
          old=frozen,source=meta,features=fingerprint(features0),before=measure(model,x,y),
          engine=str(torch.__version__),rates=w.tolist(),lr=.05,adjust=195)
    opt=torch.optim.Adam(model.open.parameters(),lr=cfg["lr"],foreach=False)
    early=phase=="pre"
    path=d/(phase+".json")
    if path.exists():
        previous=read(path)
        assert cfg==previous["cfg"]
        checkpoint(d,100 if early else STEPS,cfg,previous["mark"])
        return
    log=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["records"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        log=pre["records"][:100]
        assert saved["log"]==pin(log)
    for k in range(len(log)+1,111 if early else STEPS+1):
        r=optimise(model,opt,x,y,w)
        r["j"]=k
        if k==1 or 100<=k<=110 or k%80==0:
            r.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),miss=measure(model,x,y))
            guard(h,begin)
        if not early and k<=110:assert pre["records"][k-1]==r
        log.append(r)
        if k in (100,STEPS):
            mark=snapshot(d,k,dict(cfg=cfg,step=k,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
    assert untouched(model)==frozen
    guard(h,begin)
    spent=time.monotonic()-begin
    save(path,dict(cfg=cfg,records=log,mark=mark,replay=0 if early else 10,seconds=spent))
    print("SWITCHPLATER",i,a,phase,len(log),cfg["before"],log[-1]["miss"],round(spent,3),flush=True)


def load(h,i,a,device="cpu"):
    d=place(h,i,a)
    pre,end=(read(d/f"{s}.json")for s in ("pre","fit"))
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["i"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["steps"]==STEPS and cfg["adjust"]==195 and end["replay"]==10
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert pre["records"]==end["records"][:110]and len(end["records"])==STEPS
    assert all(k+1==r["j"]for k,r in enumerate(end["records"]))
    for book,k in ((pre,100),(end,STEPS)):
        restored=checkpoint(d,k,cfg,book["mark"])
        assert restored["log"]==pin(book["records"][:k])
        assert book["records"][k-1]["model"]==fingerprint(restored["net"])
    model,ref=start(h,i)
    assert ref["mark"]["file"]==cfg["origin"]and cfg["start"]==fingerprint(model.state_dict())
    assert untouched(model)==cfg["old"]
    model.load_state_dict(restored["net"],strict=True)
    assert untouched(model)==cfg["old"]
    return model.eval().to(device),end


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i=int(tag)
        guard(h,time.monotonic())
        model,ref=start(h,i)
        _,__,surface,meta=fit.source(h,out,i)
        assert c.course(i)==fit.PINS[i-1]and meta==ref["cfg"]["source"]
        rows0=features(surface,i,model)
        for a in ARMS:train(h,i,a,sys.argv[3],rows0,meta)
