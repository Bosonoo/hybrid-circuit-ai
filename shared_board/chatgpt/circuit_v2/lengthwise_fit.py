"""LENGTHWISE. Same 1,617 moving write coefficients, changed text distance only."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lengthwise_cases as c
import byname_fit as anchor
import guestword_run as prior
from byname_fit import pin,LR,torch,sha,save,read,snapshot,checkpoint,studio,calibrate,lock,step,fingerprint
DECK="185b5b44355b16e09b2b0fe6946ee51ce7a03cad7afa91a6b2b7b4eba0a4d5c9"
COURSE=(("5a1cb7b1792b025334f0e0997bc1ba66a5989e85c7b68918374cca044918ada0","81c013babcb77e7079a83d4348f456d661023d90616d73773e9a35876c635466"),
        ("259e66e854295d6f8c0cb10b61e19f577f13ec4260eee796abfd09f8dc0d55d4","5f74a3fe04423039f3f7d994da9969f3aeb7c612ec4c9230971ae0b5014041db"),
        ("6296951fa037fa84205fcdb35445304f3924279a579201dbe84c4c813d7d20dc","144a53645c5cbc01a3ddc6325a3a6037c08ea08c7975834281be391230afd9e8"))
BUDGET=((184150,233520),(184415,234016),(184366,233856))


def files():
    return {**prior.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                            ("nameplate_cases","lengthwise_cases","lengthwise_fit")}}


def path(home,i,a=None):
    assert i in (1,2,3)and a in (None,*c.ARMS)
    d=home/"v2lengthwise28"/str(i)/(a or "")
    assert d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(home,t):
    prior.guard(home,t)
    assert time.monotonic()-t<3600
    assert sum(p.stat().st_size for p in (home/"v2lengthwise28").rglob("*")if p.is_file())<2**30


def parent(home,i):
    layer,gate,s,meta,_=prior.parent(home,i)
    row,=[v for v in prior.rows("runs","guestword")if v["seed"]==i]
    assert sha(prior.path(home,i)/"repeat.json")==row["replay"]
    assert all(row[k]==v for k,v in meta.items())and c.digest()==DECK
    return layer,gate,s,dict(**meta,guest=row["exam"])


def fit(home,i,arm,phase,original,surface,lessons):
    assert phase in ("pre","fit")and arm in c.FIT
    d=path(home,i,arm)
    t=time.monotonic()
    guard(home,t)
    torch.manual_seed(558197+i)
    layer=copy.deepcopy(original)
    frozen,train=calibrate(layer)
    opt=torch.optim.Adam(train,lr=LR,foreach=False)
    lam=2.
    cnt=sum(v.numel()for v in train)
    assert cnt==1650 and cnt-layer.saline.weight[0].numel()-1==1617
    cfg=dict(seed=i,author=studio.evidence(i,"mixed")["model"],floor=fingerprint(original.state_dict()),
          arm=arm,steps=c.STEPS,batch=c.K,rate=LR,clip=1,scale=lam,trained=cnt,
          fixed=lock(original),code=files(),text=COURSE[i-1][c.FIT.index(arm)],engine=str(torch.__version__),deck=DECK)
    assert pin(lessons)==cfg["text"]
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
    print("LENGTHWISE",i,arm,len(log),cnt,round(r["loss"],5),round(time.monotonic()-t,1),flush=True)


def load(home,i,arm,original):
    assert arm in c.FIT
    d=path(home,i,arm)
    x,y=[read(d/(s+".json"))for s in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==arm and cfg["deck"]==DECK
    assert cfg["text"]==COURSE[i-1][c.FIT.index(arm)]and cfg["code"]==files()and cfg["fixed"]==lock(original)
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
    start=time.monotonic()
    guard(home,start)
    original,_,surface,meta=parent(home,i)
    assert BUDGET[i-1]==c.exposure(i)
    lessons=[list(x)for x in zip(*(c.practice(i,j)for j in range(1,c.STEPS+1)),strict=True)]
    assert tuple(map(pin,lessons))==COURSE[i-1]
    assert LR==.0015
    for a,course in zip(c.FIT,lessons,strict=True):
        if mode=="check":
            layer=copy.deepcopy(original)
            frozen,train=calibrate(layer)
            assert sum(p.numel()for p in train)==1650
            opt=torch.optim.Adam(train,lr=LR,foreach=False)
            for n in (0,172,383):
                rec=step(layer,frozen,train,opt,surface,course[n],2.)
                assert rec["grad"]>0. and lock(layer)==lock(original)
            assert fingerprint(frozen.state_dict())==fingerprint(original.state_dict())==meta["model"]
            print("LENGTHWISE",i,a,"checked",rec["grad"],flush=True)
        else:fit(home,i,a,mode,original,surface,course)
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for labid in sys.argv[3:]:phase(Path(sys.argv[1]),int(labid),sys.argv[2])
