"""DUOLOGUE. Joint command, competing voices and route practice. No test observations."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_fit as prior
import fourfold_fit as pair
from cantilever_fit import (torch,read,save,sha,pin,fingerprint,previous,setup,Floor,cell,x,stream,
         PARAMS,STEPS,DECK,PRAC,EXTRA,snapshot,checkpoint)
from fourfold_fit import sample,signed,F

ROOT="v2duologue29"
ARMS=("together","equal","shifted")
MODES=("direct","original","control",*ARMS)


def place(h,i,a=""):
    assert h.is_dir()and h.is_absolute()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    d=h/ROOT/str(i)/a
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30+16*2**20
    assert all(sum(v.stat().st_size for v in d.rglob("*")if v.is_file())<2**30-16*2**20 for d in (h/ROOT).iterdir())


def code():
    return dict(routes=pin(prior.code()),pairs=pin(pair.code()),fit=sha(Path(__file__)))


def material(h,out,i):
    start=time.monotonic()
    d=place(h,i)
    guard(h,start)
    paths,meta=x.material(h,out,i)
    routes=[]
    for k in range(128):
        group,_=paths.pop(0)
        routes.append([(x.mapped(a,"middlecov"),*v)for a,*v in group])
    assert not paths and len(routes)==128 and all(len(s)==3 for s in routes)
    cache=read(x.place(h,i)/"material.json")
    if not (d/"material.json").exists():save(d/"material.json",cache)
    assert read(d/"material.json")==cache
    _,earlier=prior.load(h,i,"middlecov")
    quotes,document=pair.x.training(h,i)
    _,reference=pair.load(h,i,"equal",document)
    assert document["cfg"]["actor"]==cache["cfg"]["actor"] and document["cfg"]["basis"]==cache["cfg"]["basis"]
    assert reference["cfg"]["start"]==meta["initial"]==earlier["cfg"]["initial"]
    assert meta["material"]==earlier["cfg"]["material"]
    words=[]
    for j,k in enumerate(stream(i)*4):
        round_=j//128
        batch,y=sample(i,k,round_,"together",quotes)
        assert len(y)==32 and not batch[0][:,:,39].count_nonzero()
        view=int(batch[2].sum())
        assert reference["rows"][j]["words"]==view and reference["rows"][j]["batch"]==k
        counts=[int(routes[k][z][0][2].sum())for z in (round_%2,2)]
        assert earlier["rows"][j]["batch"]==k and earlier["rows"][j]["pieces"]==counts[0]
        words.append(counts+[view])
    guard(h,start)
    entries=fingerprint(routes)
    words=sum(map(sum,words))
    memo=pin((entries,pin(document)))
    info=dict(meta,earlier=meta["material"],paths=entries,voices=pin(document),material=memo,
              reference=reference["mark"]["file"],baseline=earlier["mark"]["file"],
              base_words=meta["pieces"],pieces=words)
    return (routes,quotes),info


def lesson(m,v,views,a):
    # The first two losses preserve precisely the CANTILEVER objectives and their positions.
    earlier,row=previous.base.cell.lesson(m,v[0])
    second,added=previous.base.cell.lesson(m,v[1])
    batch,y=views
    logits=m(batch)[0]
    target=F.nll_loss(logits,y)
    helper=signed(logits,"shift"if a=="shifted"else a)
    total=(earlier+second+target+.05*helper)/3
    hit=logits.argmax(1)==y
    words=int(batch[2].sum())
    row.update(new_yes=added["yes"],more=added["n"],terms=words+added["pieces"],voice=words,
         recent=int(hit.sum()),twins=int(hit.view(8,4)[:,2:].all(1).sum()),active=int(y.numel()),
         sweep=round(float(second.detach())*1.e6),command2=round(float(target.detach())*1.e6),
         align=round(float(helper.detach())*1.e6),total=round(float(total.detach())*1.e6))
    return total,row


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=cell.create(i,'middlecov').train()
    paths,quotes=material
    assert fingerprint(model.state_dict())==info["initial"]
    cfg=dict(seed=i,arm=a,init=seed,steps=STEPS,lr=.004,n=PARAMS,added=0,deck=DECK,exam=EXTRA,
             engine=str(torch.__version__),code=code(),start=fingerprint(model.state_dict()),**info)
    if dest.exists():
        record=read(dest)
        assert record["cfg"]==cfg
        checkpoint(d,100 if pre else STEPS,cfg,record["mark"])
        return
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    trace=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        q=checkpoint(d,100,cfg,early["mark"])
        model.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        trace=early["rows"][:100]
        assert q["log"]==pin(trace)and fingerprint(opt.state_dict())==trace[-1]["optimizer"]
    order=stream(i)*4
    assert pin(order)==info["order"]
    t0=time.monotonic()
    for j in range(1+len(trace),111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        batch=sample(i,k,(j-1)//128,"together",quotes)
        loss,row=lesson(model,(paths[k][flip],paths[k][2]),batch,a)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,mirror=flip,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       writer=fingerprint(model.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        trace.append(row)
        if j in (100,1024,2048,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
            if j==1024:early=mark
            if j==2048:mid=mark
            print("DUOLOGUE",i,a,j,row["total"],round(time.monotonic()-t0,1),flush=True)
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(paths)==cfg["paths"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,
                early=None if pre else early,mid=None if pre else mid,replay=0 if pre else 10))


def load(h,i,a):
    if a=="control":
        return prior.load(h,i,"middlecov")
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i)*4)and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    assert cfg["extract"]==pin(read(place(h,i)/"material.json"))
    assert cfg["voices"]==pin(read(pair.folder(h,i)/"material.json"))
    for mark,j in ((x["mark"],100),(y["early"],1024),(y["mid"],2048),(y["mark"],STEPS)):
        q=checkpoint(d,j,cfg,mark)
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
        assert q["log"]==pin(y["rows"][:j])and fingerprint(q["net"])==y["rows"][j-1]["model"]
    dst=cell.create(i,"middlecov").eval().requires_grad_(False)
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    data,info=material(h,out,i)
    for a in ARMS:fit(h,i,mode,a,data,info,time.monotonic())
    if mode=="fit":
        r=load(h,i,"control")[1]
        v=[load(h,i,a)[1]for a in ARMS]
        for k in ("n","initial","base","author","old","order","practice"):
            assert all(q["cfg"][k]==r["cfg"][k]for q in v)
        for k in ("batch","mirror","active","more","pieces"):
            assert len({pin([x[k]for x in q["rows"]])for q in (r,*v)})==1
        for k in ("terms","voice"):
            assert len({pin([x[k]for x in q["rows"]])for q in v})==1
        print("DUOLOGUE",i,"restart 10, earlier and new words",info["base_words"],info["pieces"],flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
