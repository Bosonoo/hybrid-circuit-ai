"""TREBLE. Fit only the new shared authority current and prior command coefficients."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import swivel_material as data
import stencil_fit as prior
from swivel_material import torch,pin,read,sha,save,fingerprint,guard,earlier
from stencil_fit import (snapshot,setup,lesson,schedule,combine as choice,parent,step_info,restore,TRIALS,LR)


import swivel_fit as ref
import treble_cases as cases
import treble_cell as cell
from subtext_fit import QUOTED

ROOT="v2treble29"
STAMP=("eb12a7ffd5794aeca922a0e977bf8fb53f4b9ae0ce773c32615a9c2f8eff1fcc",
       "cc7f990b8eb5a4f5f4ab0991bb2bd017e41cfa75cc4893f0d01390ea306817d9",
       "285a47f3c9f2acf2473a1ba0cce6f511cdc962e418a410467b11f58a08288c6d")


def folder(h,i,a=""):
    assert h.resolve()==h and h.is_dir()and i in (1,2,3)and a in ("",*cases.TRAIN)
    d=h/ROOT/str(i)/a
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def space(d,t,extra=0,limit=7200):
    guard(d,t,extra,limit)
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())+extra<96*2**20


def code():
    return dict(prior=pin(ref.code()),cases=sha(Path(cases.__file__)),cell=sha(Path(cell.__file__)),
                borders=sha(Path(sys.modules[cell.spans.__module__].__file__)),fit=sha(Path(__file__)))


def reader(h,i,hdr,a):
    original,old=parent(h,i,hdr)
    actor=cell.Reader(original,a)
    assert not actor.extra.count_nonzero()
    return actor.requires_grad_(False).eval(),old


def config(i,a,hdr,note,old):
    assert a in cases.TRAIN and note["arm"]=="voice" and note["cfg"]==hdr
    return dict(seed=i,arm=a,prior=pin(hdr),start=hdr["initial"],file=hdr["base"],
                sources=pin(note),paths=old["cfg"]["paths"],voices=old["cfg"]["voices"],
                aux_ppm=0 if a=="span"else 250000,design=STAMP[i-1],fit=code(),steps=TRIALS,lr=LR,engine=str(torch.__version__),
                n=7095,goal="together",order=pin(schedule(i)),older=pin(old))


def load(h,i,a,hdr=None):
    if hdr is None:hdr=data.origin(h,i)
    if a=="voice":return ref.load(h,i,a,hdr)
    model,old=reader(h,i,hdr,a)
    d=folder(h,i,a)
    note=read(data.folder(h,i,"voice")/"material.json")
    cfg=config(i,a,hdr,note,old)
    before,after=[read(d/(phase+".json"))for phase in ("pre","fit")]
    assert before["cfg"]==cfg==after["cfg"]
    assert len(before["rows"])==110 and after["rows"][:110]==before["rows"]
    assert len(after["rows"])==TRIALS and [r["batch"]for r in after["rows"]]==schedule(i)
    assert after["replayed"]==10 and after["receipts"]["100"]==before["receipts"]["100"]
    for n in (100,512,TRIALS):record=restore(d,n,cfg,after)
    model.load_state_dict(record["net"],strict=True)
    assert fingerprint(model.state_dict())==after["rows"][-1]["model"]!=hdr["initial"]
    return model,after


def fit(h,i,a,mode,hdr,course,practice,previous):
    assert mode in ("pre","fit") and a in cases.TRAIN
    d=folder(h,i,a)
    clock=time.monotonic()
    watch=lambda:space(d.parent,clock,8*2**20,3600)
    watch()
    material,more,regular,comparison=practice
    model,old=reader(h,i,hdr,a)
    cfg=config(i,a,hdr,material,old)
    assert previous["paths"]==cfg["paths"] and previous["voices"]==cfg["voices"]
    dst=d/(mode+".json")
    assert dst.resolve()==dst
    if dst.exists():
        record=read(dst)
        assert record["cfg"]==cfg
        if mode=="fit":load(h,i,a,hdr)
        else:restore(d,100,cfg,record)
        return
    paths,quotes=course
    model.requires_grad_(True).train()
    opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
    order=schedule(i)
    pre=mode=="pre"
    logs=[]
    receipts={}
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        saved=restore(d,100,cfg,early)
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        receipts.update(early["receipts"])
        logs=early["rows"][:100]
        assert all(logs[-1][k]==v for k,v in step_info(model,opt).items())
    for j in range(len(logs)+1,111 if pre else TRIALS+1):
        k=order[j-1]
        r=(j-1)//128
        q=choice(i,k,r,"choice",quotes,more if r%2 else regular)
        opt.zero_grad(set_to_none=True)
        total,metrics=lesson(model,(paths[k][r%2],paths[k][2]),q,cfg["goal"])
        ids=list(QUOTED)
        x,_,v=q[0]
        mask=(x[ids],None,v[ids])
        y=torch.tensor(cases.labels(i,k,r))
        if j==1:
            before,_=parent(h,i,hdr)
            assert all(torch.equal(l,f)for l,f in zip(before(q[0]),model(q[0]),strict=True))
        probe,active=model.assist(mask,y)
        total=total+(cfg["aux_ppm"]*1.e-6)*probe
        metrics.update(native=metrics["total"],total=round(float(total.detach())*1.e6),
                       extra=round(float(probe.detach())*1.e6),correct=active,labels=pin(y.tolist()))
        assert total.isfinite()
        total.backward()
        if j==1:assert model.extra.grad.abs().max()>0
        metrics["strength"]=round(float(model.extra.grad.norm())*1.e6)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        old_step=old["rows"][j-1]
        assert old_step["batch"]==k and metrics["pieces"]==old_step["pieces"]
        assert metrics["terms"]-metrics["voice"]==old_step["terms"]-old_step["voice"]
        assert metrics["voice"]==comparison[j-1]["voice"]
        metrics.update(step=j,batch=k,norm=round(float(norm)*1.e6),mirror=r%2)
        if j==1 or 100<=j<=110 or j%128==0:
            metrics.update(**step_info(model,opt))
            watch()
        if not pre and j<=110:assert metrics==early["rows"][j-1]
        if j==1:assert metrics["native"]==comparison[0]["total"]
        logs.append(metrics)
        if j in (100,512,TRIALS):
            receipts[str(j)]=snapshot(d,j,dict(step=j,net=model.state_dict(),opt=opt.state_dict(),cfg=cfg,log=pin(logs)))
            print("TREBLE",i,a,j,metrics["total"],sum(row["recent"]for row in logs[-32:]),
                  round(time.monotonic()-clock,1),flush=True)
    watch()
    save(dst,dict(cfg=cfg,receipts=receipts,rows=logs,seconds=time.monotonic()-clock,replayed=0 if pre else 10))


def phase(h,i,mode):
    assert mode in ("pre","fit")
    cfg=data.origin(h,i)
    assert pin(cases.audit(i))==STAMP[i-1]
    _,base=load(h,i,"voice",cfg)
    regular,_=data.original.load(h,i,data.base(cfg))
    views,info=earlier.material(h,h/"v2inlet27",i)
    assert fingerprint(views[0])==info["paths"]
    before=fingerprint(views[1])
    for a in cases.TRAIN:
        changed,receipt=data.load(h,i,cfg,"voice")
        assert all(torch.equal(b[1],c[1])for b,c in zip(regular,changed,strict=True))
        fit(h,i,a,mode,cfg,views,(receipt,changed,regular,base["rows"]),info)
        del changed
    assert fingerprint(views[0])==info["paths"]and fingerprint(views[1])==before
    if mode=="fit":
        logs=[load(h,i,a,cfg)[1]["rows"]for a in cases.ARMS]
        for key in ("batch","pieces","mirror","active","more","terms","voice"):
            assert len({pin([row[key]for row in seq])for seq in logs})==1
        assert len({seq[-1]["model"] for seq in logs})==4
        print("TREBLE replay",i,10,sum(r["pieces"]+r["terms"]for r in logs[0]),flush=True)


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
