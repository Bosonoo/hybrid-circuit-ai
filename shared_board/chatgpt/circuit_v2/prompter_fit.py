"""PROMPTER. The identical HELMSMAN Balanced course and optimizer, changed interaction geometry only."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_cell as cell
import helmsman_fit as previous
from helmsman_fit import (pin,DECK,EXTRA,PRAC,Floor,torch,sha,fingerprint,read,save,STEPS,
                              checkpoint,snapshot,stream,setup)
from prompter_cell import Phrase,PARAMS,ARMS,MODES
ROOT="v2prompter29"


def code():
    return dict(previous=pin(previous.code()),contact=sha(Path(cell.__file__)),fit=sha(Path(__file__)))


def place(h,i,a=""):
    d=h/ROOT/str(i)/a
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=Phrase(a).train()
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
        assert q["log"]==pin(trace)
    order=stream(i)
    assert pin(order)==info["order"]
    t0=time.monotonic()
    for j in range(1+len(trace),111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        opt.zero_grad(set_to_none=True)
        loss,row=previous.combined(model,"balanced",material[k],flip)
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
        if j in (100,STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(material)==cfg["material"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,replay=0 if pre else 10))
    print("PROMPTER",i,a,j,trace[-1]["writer"][:12],trace[-1]["new_yes"],round(elapsed,1),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    for r,j in ((x,100),(y,STEPS)):
        q=checkpoint(d,j,cfg,r["mark"])
        assert q["log"]==pin(r["rows"][:j])and fingerprint(q["net"])==r["rows"][j-1]["model"]
    dst=Phrase(a).eval().requires_grad_(False)
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    baseline,ref=previous.load(h,i,"balanced")
    floor=Floor(h,out,i)
    mat,info=previous.packets(h,i,floor,t)
    assert all(ref["cfg"][k]==v for k,v in info.items())
    assert ref["cfg"]["material"]==fingerprint(mat)
    for a in ARMS:fit(h,i,mode,a,mat,info,t)
    if mode=="fit":
        proofs=[load(h,i,a)[1]["rows"]for a in ARMS]+[ref["rows"]]
        for name in ("batch","pieces","terms","mirror","more","active"):
            assert len({pin([r[name]for r in trace])for trace in proofs})==1
        print("PROMPTER exposure through exact original packets",info["pieces"],flush=True)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
