"""TRIMTAB. Use the identical VIADUCTR tuition on the in-place CARGO reader."""
from pathlib import Path
import sys,copy,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import drydock_run as start
import viaductr_fit as learn
from viaductr_fit import (pin,lock,calibrate,step,LR,DECK,COURSE,plan,c,checkpoint,
                          snapshot,fingerprint,read,save,sha,torch)

ROOT="v2trimtab28"


def files():
    return dict(code=sha(Path(__file__)),prior=pin(learn.files()),source=pin(start.code()))


def path(home,i,arm=""):
    assert i in (1,2,3)and arm in ("","keep")and home.is_dir()and home==home.resolve()
    d=home/ROOT/str(i)/arm
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>17*2**30
    assert sum(x.stat().st_size for x in (home/ROOT).rglob("*")if x.is_file())<2**31


def source(i):
    z,=[v for v in start.rows("runs","bulkhead")if v["seed"]==i]
    return z


def fit(home,i,arm,phase,original,surface,lessons):
    assert phase in ("pre","fit")and arm=="keep"
    d=path(home,i,arm)
    t=time.monotonic()
    guard(home,t)
    torch.manual_seed(915928+i)
    layer=copy.deepcopy(original)
    frozen,train=calibrate(layer)
    assert sum(t.numel()for t in original.parameters())==12490
    opt=torch.optim.Adam(train,lr=LR,foreach=False)
    lam=2. if arm=="keep"else 0.
    cnt=sum(v.numel()for v in train)
    assert cnt-33==1617 and source(i)["current"]==fingerprint(original.state_dict())
    cfg=dict(seed=i,author=source(i)["source"],floor=fingerprint(original.state_dict()),
          arm=arm,steps=c.STEPS,batch=c.K,rate=LR,clip=1,scale=lam,trained=cnt,
          fixed=lock(original),code=files(),text=COURSE[i-1],engine=str(torch.__version__),deck=DECK)
    startfile=d/"pre.json"
    f=d/(phase+".json")
    pre=phase=="pre"
    if f.exists():
        receipt=read(f)
        assert receipt["cfg"]==cfg
        checkpoint(d,100 if pre else c.STEPS,cfg,receipt["mark"])
        return
    log=[]
    if not pre:
        prev=read(startfile)
        assert prev["cfg"]==cfg
        p=checkpoint(d,100,cfg,prev["mark"])
        layer.load_state_dict(p["net"],strict=True)
        opt.load_state_dict(p["opt"])
        log=prev["log"][:100]
        assert p["log"]==pin(log)
    for j in range(len(log)+1,111 if pre else c.STEPS+1):
        r=step(layer,frozen,train,opt,surface,lessons[j-1],lam)
        r["j"]=j
        if j in (1,100,c.STEPS)or j%64==0 or 101<=j<=110:
            guard(home,t)
            assert lock(layer)==cfg["fixed"]
            r.update(model=fingerprint(layer.state_dict()),optimizer=fingerprint(opt.state_dict()))
        if not pre and 101<=j<=110:assert r==prev["log"][j-1]
        log.append(r)
        if j in (100,c.STEPS):
            mark=snapshot(d,j,dict(cfg=cfg,step=j,net=layer.state_dict(),opt=opt.state_dict(),log=pin(log)))
    assert cfg["floor"]==fingerprint(frozen.state_dict())==fingerprint(original.state_dict())
    assert fingerprint(layer.state_dict())!=cfg["floor"]
    save(f,dict(log=log,cfg=cfg,mark=mark,replay=0 if pre else 10,seconds=time.monotonic()-t))
    print("TRIMTAB",i,arm,len(log),cnt,round(r["loss"],5),round(time.monotonic()-t,1),flush=True)


def load(home,i,arm,original):
    assert arm=="keep"
    d=path(home,i,arm)
    x,y=[read(d/(s+".json"))for s in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==arm and cfg["deck"]==DECK
    assert cfg["text"]==COURSE[i-1]and cfg["code"]==files()and cfg["fixed"]==lock(original)
    assert cfg["author"]==source(i)["source"] and cfg["floor"]==fingerprint(original.state_dict())
    assert len(x["log"])==110 and len(y["log"])==c.STEPS and x["log"]==y["log"][:110]and y["replay"]==10
    for r,k in ((x,100),(y,c.STEPS)):
        p=checkpoint(d,k,cfg,r["mark"])
        assert p["log"]==pin(r["log"][:k])and fingerprint(p["net"])==r["log"][k-1]["model"]
    layer=copy.deepcopy(original)
    layer.load_state_dict(p["net"],strict=True)
    assert lock(layer)==cfg["fixed"]
    return layer.eval().requires_grad_(False),x,y


def phase(h,out,i,mode):
    assert c.digest()==DECK
    stack,_,_,stats=start.old.source(h,out,i)
    assert all(source(i)[k]==v for k,v in stats.items())
    f,_,s,_,keep=stack
    assert len(list(f.parameters()))==22
    assert all(not torch.equal(v,keep.get_parameter(k))for k,v in f.named_parameters())
    assert len(c.holdout())==120 and not c.words()&c.holdout()
    assert all(len(s.ids(k))<6 for k in c.words()|c.holdout())
    assert torch.unique(learn.lab.code(s,[sorted(c.holdout())])[0,:,:learn.ADDR],dim=0).size(0)==120
    fit(h,i,"keep",mode,f,s,plan(i))
    if mode=="fit":load(h,i,"keep",f)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    start.pa.fit.setup()
    for labid in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(labid),sys.argv[3])
