"""CANTILEVER. Cross readout and current source while hearing all three training streams."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_material as x
from cantilever_material import (torch,read,save,sha,pin,fingerprint,place,guard,previous,
                       ARMS,MODES,ROOT,setup,Floor,cell)
from truss_fit import (stream,PARAMS,STEPS,DECK,PRAC,EXTRA,snapshot,checkpoint)


def code():
    return dict(prior=pin(x.code()),fit=sha(Path(__file__)))


def create(i,a):
    assert a in ARMS
    torch.manual_seed(194983+i*557)
    net=cell.Response(True)if a.endswith("cov")else cell.Phrase("close")
    assert sum(p.numel()for p in net.parameters())==PARAMS==7047
    # The competing view is withheld from the trainable function and receives no gradients.
    def select(_,args):
        return (x.mapped(args[0],a),*args[1:])
    net.register_forward_pre_hook(select)
    return net


def fit(h,i,mode,a,material,info,t):
    assert mode in ("pre","fit")and a in ARMS
    d=place(h,i,a)
    dest=d/(mode+".json")
    pre=mode=="pre"
    seed=194983+i*557
    torch.manual_seed(seed)
    model=create(i,a).train()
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
    order=stream(i)*4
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
        if j in (100,1024,2048,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
            if j==1024:early=mark
            if j==2048:mid=mark
            print("CANTILEVER",i,a,j,row["total"],round(time.monotonic()-t0,1),flush=True)
    elapsed=time.monotonic()-t0
    if not pre:assert sum(v["pieces"]+v["terms"]for v in trace)==cfg["pieces"]
    assert fingerprint(material)==cfg["material"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,
                early=None if pre else early,mid=None if pre else mid,replay=0 if pre else 10))


def load(h,i,a):
    if a=="control":
        import truss_fit
        return truss_fit.load(h,i,"close")
    d=place(h,i,a)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["deck"]==DECK and cfg["exam"]==EXTRA and cfg["practice"]==PRAC[i-1]
    assert cfg["engine"]==str(torch.__version__)and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["order"]==pin(stream(i)*4)and cfg["steps"]==STEPS and cfg["lr"]==.004
    assert len(x["rows"])==110 and len(y["rows"])==STEPS and x["rows"]==y["rows"][:110]and y["replay"]==10
    assert cfg["extract"]==pin(read(place(h,i)/"material.json"))
    for mark,j in ((x["mark"],100),(y["early"],1024),(y["mid"],2048),(y["mark"],STEPS)):
        q=checkpoint(d,j,cfg,mark)
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
        assert q["log"]==pin(y["rows"][:j])and fingerprint(q["net"])==y["rows"][j-1]["model"]
    dst=create(i,a).eval().requires_grad_(False)
    dst.load_state_dict(q["net"],strict=True)
    assert fingerprint(dst.state_dict())==y["rows"][-1]["writer"]
    return dst,y


def phase(h,out,i,mode):
    data,info=x.material(h,out,i)
    for a in ARMS:fit(h,i,mode,a,data,info,time.monotonic())
    if mode=="fit":
        raw=load(h,i,"control")[1]
        fits=[load(h,i,a)[1]for a in ARMS]
        for k in ("n","initial","base","author","old","order","practice","pieces"):
            assert all(r["cfg"][k]==raw["cfg"][k]for r in fits)
        assert all(r["cfg"]["raw_material"]==raw["cfg"]["material"]for r in fits)
        for k in ("batch","mirror","active","more","pieces","terms"):
            assert len({pin([row[k]for row in r["rows"]])for r in (raw,*fits)})==1
        print("CANTILEVER",i,"restart 10, matched words",info["pieces"],flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
