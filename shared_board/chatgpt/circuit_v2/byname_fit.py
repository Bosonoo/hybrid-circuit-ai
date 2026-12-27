"""BYNAME. Calibrate only the existing relationship deposit from unconnected facts."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_cases as c
import viaduct_probe as lab
from viaduct_probe import studio,sha,read,save,guard,fingerprint,torch,ADDR
from farthread_fit import snapshot,checkpoint
from byname_cases import pin
from torch.nn import functional as F

DECK="a1034ac2b6ecf1e237e39aaef1a2ab268838c2e4685c167164a1cb6677246306"
COURSE=("1c36b3d8839a70ef1671cc1d0f51c1a607d9d0fbf301e899ed6f32815f529e3e",
        "4110f672137a335075ba4c45293516ca204d08929c0aa69e945713e3b689e75d",
        "2067bc48772cdba5969f5a92ba54235d5ec9070147eee9b8125982b547a0cfe6")
ADJUST=("offer","accept","source","target","saline")
LR=.0015


def files():
    return {**lab.version(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
            ("byname_cases","byname_fit","viaductr_cases","viaduct_cases","broadloom_cell","farthread_fit","brocade_cases")}}


def path(home,i,a=None):
    assert i in (1,2,3)and a in (None,*c.ARMS)
    d=home/"v2byname28"/str(i)/(a or "")
    assert d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def load_base(home,i):
    assert c.digest()==DECK
    agent=studio.load_model(home,i,"mixed")
    assert fingerprint(agent.net.state_dict())==studio.evidence(i,"mixed")["model"]
    surf=agent.surface
    surf.mem={}
    floor=agent.net.floor
    assert sum(x.numel()for x in floor.parameters())==12490
    assert all(len(surf.ids(k))<6 for k in c.words()|c.holdout())
    assert not c.words()&c.holdout()
    assert torch.unique(lab.code(surf,[sorted(c.holdout())])[0,:,:ADDR],dim=0).size(0)==len(c.holdout())
    assert all(len(surf.ids(v))<=4 for sample in c.deck()for z in sample["roles"]for v in z)
    assert all(len(surf.ids(x))<=4 for x in c.holdout())
    return floor,surf


def plan(i):
    lessons=[c.practice(i,t)for t in range(1,c.STEPS+1)]
    assert pin(lessons)==COURSE[i-1]
    return lessons


def lock(layer):
    # Keep the question component of the shared two-output projection frozen too.
    return fingerprint({n:(x[0]if n.startswith("saline.")else x)for n,x in layer.state_dict().items()
                        if n.split(".")[0]not in ADJUST[:-1]})


def calibrate(layer):
    before=copy.deepcopy(layer)
    before.eval().requires_grad_(False)
    for name in ADJUST:getattr(layer,name).requires_grad_(True)
    train=[v for v in layer.parameters()if v.requires_grad]
    assert len(train)==2*len(ADJUST)
    return before,train


def spent(layer,seen):
    v=layer.activity(seen)[1]
    return torch.cat((v,1.-v.sum(2,True)),2)


def step(layer,frozen,parameters,opt,surface,batch,w):
    x,link,old=zip(*batch,strict=True)
    view=surface.lines(x)
    protect=surface.lines(old)
    # Only the displayed x goes to the deposit. Queries and desired
    # destination codes enter after the complete update in the loss path.
    opt.zero_grad(set_to_none=True)
    keys,p,*_=layer.activity(view)
    state=lab.update(layer,[(keys,p@view[1],p.sum(-1,True),view)],"settle")
    src=lab.code(surface,[[u for u,v in z]for z in link])[:,:,:ADDR]/8.
    dst=lab.code(surface,[[v for u,v in z]for z in link])
    assert dst.shape==(c.K,4,256)and not src.requires_grad and not dst.requires_grad
    readback=src@state
    miss=F.mse_loss(readback,dst)
    idle=((dst[:,:,:ADDR]/8.)@state[:,:,:ADDR]).square().mean()
    kept=spent(layer,protect)
    original=spent(frozen,protect)
    d=(kept-original).square().sum(2)
    anchor=d.masked_select(protect[2]).mean()
    error=miss+.25*idle+w*anchor
    assert torch.isfinite(error)
    error.backward()
    assert all(v.grad is not None for v in parameters)
    assert not layer.saline.weight.grad[0].any()and not layer.saline.bias.grad[0].any()
    total=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=error.item(),direct=miss.item(),idle=idle.item(),drift=anchor.item(),
                grad=total.item(),n=c.K,batch=pin(batch))


def fit(home,i,arm,phase,original,surface,lessons):
    assert phase in ("pre","fit")and arm in c.ARMS
    d=path(home,i,arm)
    t=time.monotonic()
    guard(home,t)
    torch.manual_seed(915928+i)
    layer=copy.deepcopy(original)
    frozen,train=calibrate(layer)
    opt=torch.optim.Adam(train,lr=LR,foreach=False)
    lam=2. if arm=="keep"else 0.
    cnt=sum(v.numel()for v in train)
    assert cnt==1650 and cnt-layer.saline.weight[0].numel()-1==1617
    cfg=dict(seed=i,author=studio.evidence(i,"mixed")["model"],floor=fingerprint(original.state_dict()),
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
    print("BYNAME",i,arm,len(log),cnt,round(r["loss"],5),round(time.monotonic()-t,1),flush=True)


def load(home,i,arm,original):
    assert arm in c.ARMS
    d=path(home,i,arm)
    x,y=[read(d/(s+".json"))for s in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==arm and cfg["deck"]==DECK
    assert cfg["text"]==COURSE[i-1]and cfg["code"]==files()and cfg["fixed"]==lock(original)
    assert cfg["author"]==studio.evidence(i,"mixed")["model"] and cfg["floor"]==fingerprint(original.state_dict())
    assert len(x["log"])==110 and len(y["log"])==c.STEPS and x["log"]==y["log"][:110]and y["replay"]==10
    for r,k in ((x,100),(y,c.STEPS)):
        p=checkpoint(d,k,cfg,r["mark"])
        assert p["log"]==pin(r["log"][:k])and fingerprint(p["net"])==r["log"][k-1]["model"]
    layer=copy.deepcopy(original)
    layer.load_state_dict(p["net"],strict=True)
    assert lock(layer)==cfg["fixed"]
    return layer.eval().requires_grad_(False),x,y


def phase(home,i,mode):
    original,surface=load_base(home,i)
    lessons=plan(i)
    if mode=="check":
        c.check()
        frozen,parameters=calibrate(copy.deepcopy(original))
        assert fingerprint(frozen.state_dict())==fingerprint(original.state_dict())
        assert sum(p.numel()for p in parameters)==1650 and frozen.saline.weight.shape==(2,32)
        print("BYNAME",i,"checked",COURSE[i-1][:12],flush=True)
        return
    for a in c.ARMS:fit(home,i,a,mode,original,surface,lessons)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for labid in sys.argv[3:]:phase(Path(sys.argv[1]),int(labid),sys.argv[2])
