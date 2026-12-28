"""DIALECT. Change a teaching phrase on 170 of 1,024 cards. Same Close state and Adam."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_cases as case
import truss_fit as prior
from truss_fit import (previous,BASE,STEPS,pin,DECK,EXTRA,Floor,torch,sha,fingerprint,read,save,
                       checkpoint,cell,snapshot,stream,setup,PARAMS)
from dialect_cases import ARMS,MODES
ROOT="v2dialect29"
TEST="9ad7d19989096035e5b07061012df677866adfe1b1dbc5007b2521667e341883"


def code():
    return dict(parent=pin(prior.code()),fit=sha(Path(__file__)),deck=sha(Path(case.__file__)))


def place(h,i,a=""):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    d=h/ROOT/str(i)/a
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def parent(h,i,a):
    assert a in ARMS
    return prior.parent(h,i,"close")


@torch.no_grad()
def substitute(floor,i,a,base,initial,h,t):
    source=case.lesson(i,a)
    data=[]
    nwords=pieces=0
    for k,((old,initial_views),batch,new)in enumerate(zip(base,case.old.learning(i)[0],source,strict=True)):
        memory=floor.deposit([x[0]for x in batch])[-1].repeat_interleave(4,0)
        views=[]
        for index,(obs0,y0)in enumerate(initial_views):
            pairs=case.messages(new,k,index!=0,int(index==2))
            words,y=zip(*pairs,strict=True)
            u,labels,_,_=previous.base.old.pack(floor,words,y,[-1]*32,memory)
            assert torch.equal(y0,labels)and torch.equal(obs0[2],u[2])
            # Non-intervention lines (including the ask-only and quiet starts) cannot change.
            secure=[j for j in range(32)if j%4<2 or (8*k+j//4)%6!=5]
            for u0,u1 in zip(obs0,u,strict=True):assert torch.equal(u0[secure],u1[secure])
            if index:
                nwords+=int(u[2].sum())
                pieces+=sum(len(floor.surface.ids(w))for line in words for w in case.WORD.findall(line.lower()))
            views.append((u,labels))
        data.append((old,views))
        if k%16==0:guard(h,t)
    assert floor.mark["weights"]==floor.digest()
    return data,dict(initial,material=fingerprint(data),practice=pin(source),old_material=initial["material"],
                     extra_words=nwords,lexical_pieces=pieces)


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model,prior,c=parent(h,i,a)
    assert all(prior["cfg"][k]==info[k]for k in ("initial","base","old","order","author","pieces"))
    assert prior["cfg"]["material"]==info["old_material"]!=info["material"]
    manifest=dict(info,pieces=4*info["pieces"],order=pin(stream(i)*4))
    cfg=dict(seed=i,arm=a,init=seed,steps=STEPS,lr=.004,n=PARAMS,added=0,deck=DECK,exam=EXTRA,
             engine=str(torch.__version__),code=code(),start=fingerprint(model.state_dict()),
             earlier=prior["mark"]["file"],proof=pin(prior["cfg"]),**manifest)
    if dest.exists():
        r=read(dest)
        assert r["cfg"]==cfg
        checkpoint(d,BASE+100 if pre else STEPS,cfg,r["mark"])
        return
    model.train().requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    trace=prior["rows"][:]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==BASE+110
        c=checkpoint(d,BASE+100,cfg,early["mark"])
        model.load_state_dict(c["net"],strict=True)
        trace=early["rows"][:BASE+100]
        assert c["log"]==pin(trace)
    opt.load_state_dict(c["opt"])
    assert fingerprint(opt.state_dict())==trace[-1]["optimizer"]
    order=stream(i)*4
    assert pin(order)==cfg["order"]
    t0=time.monotonic()
    for j in range(1+len(trace),BASE+111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        loss,row=previous.combined(model,"balanced",material[k],flip)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,mirror=flip,norm=round(float(norm)*1.e6))
        if BASE+100<=j<=BASE+110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       writer=fingerprint(model.state_dict()))
            guard(h,t)
        if not pre and j<=BASE+110:assert row==early["rows"][j-1]
        trace.append(row)
        if j in (BASE+100,2*BASE,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
            if j==2*BASE:mid=mark
        if j%BASE==0:print("DIALECT",i,a,j,sum(q["twins"]for q in trace[-128:]),round(time.monotonic()-t0,1),flush=True)
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(material)==cfg["material"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,middle=None if pre else mid,replay=0 if pre else 10))


def load(h,i,a):
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==pin(case.lesson(i,a))
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i)*4)and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==BASE+110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:BASE+110]and y["replay"]==10
    dst,prior,_=parent(h,i,a)
    assert prior["rows"]==x["rows"][:BASE]and cfg["earlier"]==prior["mark"]["file"]
    assert cfg["proof"]==pin(prior["cfg"])and cfg["start"]==prior["rows"][-1]["writer"]
    for mark,j in ((x["mark"],BASE+100),(y["middle"],2*BASE),(y["mark"],STEPS)):
        q=checkpoint(d,j,cfg,mark)
        assert q["log"]==pin(y["rows"][:j])and fingerprint(q["net"])==y["rows"][j-1]["model"]
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    assert pin(case.manifest())==TEST and mode in ("pre","fit")
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    floor=Floor(h,out,i)
    material,info=previous.packets(h,i,floor,t)
    ref=prior.load(h,i,"close")[1]
    assert all(ref["cfg"][k]==info[k]for k in ("material","initial","base","old","author","practice"))
    for a in ARMS:
        mat,values=substitute(floor,i,a,material,info,h,t)
        fit(h,i,mode,a,mat,values,t)
        del mat
    if mode=="fit":
        proofs=[load(h,i,a)[1]["rows"]for a in ARMS]+[ref["rows"]]
        for name in ("batch","pieces","terms","mirror","more","active"):
            assert len({pin([r[name]for r in trace])for trace in proofs})==1
        assert all(r[:BASE]==ref["rows"][:BASE]for r in proofs)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
