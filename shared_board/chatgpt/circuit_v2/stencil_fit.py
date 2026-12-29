"""STENCIL. Learn only the same authority contacts. No handling of the test panels."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stencil_material as data
from stencil_material import torch,pin,read,sha,save,fingerprint,guard,folder,earlier,cases
from duologue_fit import checkpoint,snapshot,stream,lesson,setup,sample
from subtext_fit import splice,QUOTED

TRIALS=1024
LR=.001
OBJECTIVES=dict(echo="together",choice="together",match="equal",shuffle="shifted")


def code():
    return dict(parent=pin(data.code()),fit=sha(Path(__file__)),reuse=sha(Path(sys.modules[splice.__module__].__file__)))


def schedule(i):
    order=stream(i)
    assert len(order)==TRIALS
    for k in range(0,TRIALS,128):
        assert sorted(order[k:k+128])==list(range(128))
    return order


def combine(i,k,r,a,quotes,more):
    original=sample(i,k,r,"together",quotes)
    if a=="echo":return original
    result,target=splice(original,more[k])
    assert target[list(QUOTED)].tolist()==[y for s,y in cases.batch(i,k)]
    assert not result[0][:,:,39].count_nonzero()
    return result,target


def parent(h,i,cfg):
    m,r=earlier.load(h,i,"together")
    assert cfg["initial"]==fingerprint(m.state_dict())==r["rows"][-1]["model"]
    assert r["mark"]["file"]==cfg["base"] and sum(p.numel()for p in m.parameters())==7047
    return m,r


def config(i,a,hdr,material,old):
    return dict(seed=i,arm=a,prior=pin(hdr),start=hdr["initial"],file=hdr["base"],
                sources=pin(material),paths=old["cfg"]["paths"],voices=old["cfg"]["voices"],
                design=data.STAMP[i-1],fit=code(),steps=TRIALS,lr=LR,engine=str(torch.__version__),
                n=7047,goal=OBJECTIVES[a],order=pin(schedule(i)),older=pin(old))


def step_info(model,optimizer):
    return dict(model=fingerprint(model.state_dict()),optimizer=fingerprint(optimizer.state_dict()))


def restore(d,j,cfg,record):
    saved=checkpoint(d,j,cfg,record["receipts"][str(j)])
    assert saved["log"]==pin(record["rows"][:j])
    row=record["rows"][j-1]
    assert row["model"]==fingerprint(saved["net"])and row["optimizer"]==fingerprint(saved["opt"])
    return saved


def load(h,i,a,hdr=None):
    if hdr is None:hdr=data.origin(h,i)
    model,old=parent(h,i,hdr)
    if a=="parent":return model,old
    assert a in cases.TRAIN
    d=folder(h,i,a)
    note=read(d.parent/"material.json")
    assert note["cfg"]==hdr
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
    watch=lambda:guard(d.parent,clock,8*2**20,3600)
    watch()
    material,more=practice
    model,old=parent(h,i,hdr)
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
        q=combine(i,k,r,a,quotes,more)
        opt.zero_grad(set_to_none=True)
        total,metrics=lesson(model,(paths[k][r%2],paths[k][2]),q,cfg["goal"])
        assert total.isfinite()
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        old_step=old["rows"][j-1]
        assert old_step["batch"]==k and metrics["pieces"]==old_step["pieces"]
        assert metrics["terms"]-metrics["voice"]==old_step["terms"]-old_step["voice"]
        if a=="echo":assert metrics["voice"]==old_step["voice"]
        metrics.update(step=j,batch=k,norm=round(float(norm)*1.e6),mirror=r%2)
        if j==1 or 100<=j<=110 or j%128==0:
            metrics.update(**step_info(model,opt))
            watch()
        if not pre and j<=110:assert metrics==early["rows"][j-1]
        logs.append(metrics)
        if j in (100,512,TRIALS):
            receipts[str(j)]=snapshot(d,j,dict(step=j,net=model.state_dict(),opt=opt.state_dict(),cfg=cfg,log=pin(logs)))
            print("STENCIL",i,a,j,metrics["total"],sum(row["recent"]for row in logs[-32:]),
                  round(time.monotonic()-clock,1),flush=True)
    watch()
    save(dst,dict(cfg=cfg,receipts=receipts,rows=logs,seconds=time.monotonic()-clock,replayed=0 if pre else 10))


def phase(h,i,mode):
    cfg=data.origin(h,i)
    practice_record,receipt=data.load(h,i,cfg)
    views,info=earlier.material(h,h/"v2inlet27",i)
    assert fingerprint(views[0])==info["paths"]
    before=fingerprint(views[1])
    for a in cases.TRAIN:
        fit(h,i,a,mode,cfg,views,(receipt,practice_record),info)
    assert fingerprint(views[0])==info["paths"] and fingerprint(views[1])==before
    if mode=="fit":
        logs={a:load(h,i,a,cfg)[1]["rows"] for a in cases.TRAIN}
        for key in ("batch","pieces","mirror","active","more"):
            assert len({pin([row[key]for row in logs[a]])for a in cases.TRAIN})==1
        for key in ("terms","voice"):
            assert len({pin([row[key]for row in logs[a]])for a in cases.TRAIN[1:]})==1
        assert len({r[-1]["model"]for r in logs.values()})==len(cases.TRAIN)
        print("STENCIL replay",i,10,[sum(r["pieces"]+r["terms"]for r in v)for v in logs.values()])


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
