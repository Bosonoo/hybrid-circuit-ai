"""LOANWORD. Fixed position diversity and teaching the deposit itself."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loanword_cases as c
import byname_fit as anchor
import guestword_run as prior
from byname_fit import pin,LR,torch,sha,save,read,snapshot,checkpoint,studio,calibrate,lock,spent,fingerprint,lab,ADDR,F
DECK="ac9efdf5a4166e6f477408a3de47ebf2c6f6c8fa7486cb8b8b7ef82c17616fe8"
COURSE=(("4c44d0a6f422e260bedcc8f6f2d199d571befc89e6578e7e25b0638f13789238",
         "40cfe84d452b27b3654d9faa638e09dd335fca7c79aca2ec5aeb8f05b8e8b061",
         "4c44d0a6f422e260bedcc8f6f2d199d571befc89e6578e7e25b0638f13789238"),
        ("b292248ec9b3abc34cbdf8dcbb259d5792bbce5ef662b9ae2e8e58c507e5c6c2",
         "5d5810e45b74563e6ff70d0485ddbb3524fd00ae79a252648da88f106418c6c7",
         "b292248ec9b3abc34cbdf8dcbb259d5792bbce5ef662b9ae2e8e58c507e5c6c2"),
        ("4395c47cfeaef6d6266a506ebeff421365031f3679593b1206458f7595215eb2",
         "9efd5087b2c3afbdb3915d67b1dee082e455dcfe54e15c36e8a1a4fe6a44ad47",
         "4395c47cfeaef6d6266a506ebeff421365031f3679593b1206458f7595215eb2"))
BUDGET=((184150,233520),(184415,234016),(184366,233856))


def files():
    return {**prior.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                            ("nameplate_cases","lengthwise_cases","loanword_cases","loanword_fit","pinstripe_cases","vouch_cases")}}


def path(home,i,a=None):
    assert i in (1,2,3)and a in (None,*c.ARMS)
    d=home/"v2loanword28"/str(i)/(a or "")
    assert d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(home,t):
    prior.guard(home,t)
    assert time.monotonic()-t<3600
    assert sum(p.stat().st_size for p in (home/"v2loanword28").rglob("*")if p.is_file())<1536*2**20


def parent(home,i):
    layer,gate,s,meta,_=prior.parent(home,i)
    row,=[v for v in prior.rows("runs","guestword")if v["seed"]==i]
    assert sha(prior.path(home,i)/"repeat.json")==row["replay"]
    assert all(row[k]==v for k,v in meta.items())and c.digest()==DECK
    return layer,gate,s,dict(**meta,guest=row["exam"])


def step(layer,frozen,parameters,opt,surface,batch,w,lesson):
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
    # Training only. Unknown at use. No position enters activity or memory.
    paired=torch.tensor([c.positions(u,rel)for u,rel in zip(x,link,strict=True)])
    contacts=p[torch.arange(c.K)[:,None],paired[:,:,0],paired[:,:,1]]
    assert contacts.shape==(c.K,4)and contacts.min()>0
    assign=-contacts.clamp_min(1.e-30).log().mean()
    error=miss+.25*idle+w*anchor
    if lesson!="broad":error=error+.25*assign
    assert torch.isfinite(error)
    error.backward()
    assert all(v.grad is not None for v in parameters)
    assert not layer.saline.weight.grad[0].any()and not layer.saline.bias.grad[0].any()
    total=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=error.item(),direct=miss.item(),idle=idle.item(),drift=anchor.item(),
                link=assign.item(),selected=int((contacts>.5).sum()),grad=total.item(),n=c.K,batch=pin(batch))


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
          arm=arm,steps=c.STEPS,batch=c.K,rate=LR,clip=1,scale=lam,credit=.25*int(arm!="broad"),trained=cnt,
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
        r=step(layer,frozen,train,opt,surface,lessons[j-1],lam,arm)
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
    print("LOANWORD",i,arm,len(log),cnt,round(r["loss"],5),round(time.monotonic()-t,1),flush=True)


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
                rec=step(layer,frozen,train,opt,surface,course[n],2.,a)
                assert rec["grad"]>0. and lock(layer)==lock(original)
            assert fingerprint(frozen.state_dict())==fingerprint(original.state_dict())==meta["model"]
            print("LOANWORD",i,a,"checked",rec["grad"],flush=True)
        else:fit(home,i,a,mode,original,surface,course)
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for labid in sys.argv[3:]:phase(Path(sys.argv[1]),int(labid),sys.argv[2])
