"""ANTIPHON. Resolve both quoted instructions in separate training-only views."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import antiphon_material as data
import stencil_fit as prior
from antiphon_material import torch,pin,read,sha,save,fingerprint,guard,folder,earlier,cases
from stencil_fit import (snapshot,setup,lesson,schedule,combine as choice,parent,step_info,restore,TRIALS,LR)


def extra(i,k,arm,regular,solo):
    full,valid=regular
    x,seen,index=solo
    p=cases.lesson(i,k)
    labels=torch.tensor([j[-1]for j in p])
    assert labels.tolist()==[0,1]*16
    ids=index[k*32:k*32+32]
    assert seen.size(1)<=valid.size(1)
    if arm=="repeat":
        return (full.repeat(2,1,1),None,valid.repeat(2,1)),labels
    z=x.new_zeros(32,full.size(1),136)
    v=valid.new_zeros(32,full.size(1))
    v[:,:seen.size(1)]=seen[ids]
    if arm=="alone":
        z[:,:seen.size(1)]=x[ids]
    else:
        assert arm=="slice"
        take=torch.tensor([slot for row,cols,_,_ in p for slot in (row*valid.size(1)+c for c in cols)])
        assert valid.flatten()[take].all()
        z[v]=full.flatten(0,1)[take]
    assert (v.sum(1)==torch.tensor([len(cols)for _,cols,_,_ in p])).all()
    assert not z[:,:,39].count_nonzero()
    return (z,None,v),labels


def code():
    return dict(prior=pin(prior.code()),setup=pin(data.code()),training=sha(Path(__file__)))


def config(i,a,hdr,note,old):
    assert a in cases.TRAIN and note["cfg"]==hdr
    return dict(seed=i,arm=a,prior=pin(hdr),start=hdr["initial"],file=hdr["base"],
                sources=pin(note),paths=old["cfg"]["paths"],voices=old["cfg"]["voices"],
                design=data.STAMP[i-1],fit=code(),steps=TRIALS,lr=LR,engine=str(torch.__version__),
                n=7047,aux_ppm=250000,goal="together",order=pin(schedule(i)),older=pin(old))


def load(h,i,a,hdr=None):
    if hdr is None:hdr=data.origin(h,i)
    if a=="choice":return prior.load(h,i,a,data.base(hdr))
    model,old=parent(h,i,hdr)
    d=folder(h,i,a)
    note=read(d.parent/"material.json")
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
    material,more,regular,comparison=practice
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
        q=choice(i,k,r,"choice",quotes,regular)
        opt.zero_grad(set_to_none=True)
        total,metrics=lesson(model,(paths[k][r%2],paths[k][2]),q,cfg["goal"])
        aux,labels=extra(i,k,a,regular[k],more)
        pred=model(aux)[0]
        component=torch.nn.functional.nll_loss(pred,labels)
        total=total+.25*component
        metrics.update(native=metrics["total"],total=round(float(total.detach())*1.e6),
                       extra=round(float(component.detach())*1.e6),correct=int((pred.argmax(1)==labels).sum()),
                       auxiliary=int(aux[2].sum()),padded=aux[2].numel(),targets=pin(labels.tolist()))
        assert total.isfinite()
        total.backward()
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
        logs.append(metrics)
        if j in (100,512,TRIALS):
            receipts[str(j)]=snapshot(d,j,dict(step=j,net=model.state_dict(),opt=opt.state_dict(),cfg=cfg,log=pin(logs)))
            print("ANTIPHON",i,a,j,metrics["total"],sum(row["recent"]for row in logs[-32:]),
                  round(time.monotonic()-clock,1),flush=True)
    watch()
    save(dst,dict(cfg=cfg,receipts=receipts,rows=logs,seconds=time.monotonic()-clock,replayed=0 if pre else 10))


def phase(h,i,mode):
    assert mode in ("pre","fit")
    cfg=data.origin(h,i)
    _,base=load(h,i,"choice",cfg)
    regular,_=data.original.load(h,i,data.base(cfg))
    views,info=earlier.material(h,h/"v2inlet27",i)
    assert fingerprint(views[0])==info["paths"]
    before=fingerprint(views[1])
    more,receipt=data.load(h,i,cfg)
    for a in cases.TRAIN:
        fit(h,i,a,mode,cfg,views,(receipt,more,regular,base["rows"]),info)
    assert receipt["features"]==fingerprint(more)
    assert fingerprint(views[0])==info["paths"]and fingerprint(views[1])==before
    if mode=="fit":
        logs=[load(h,i,a,cfg)[1]["rows"]for a in cases.ARMS]
        for key in ("batch","pieces","mirror","active","more","terms","voice"):
            assert len({pin([row[key]for row in seq])for seq in logs})==1
        assert len({seq[-1]["model"]for seq in logs})==4
        for key in ("targets","padded"):
            assert len({pin([r[key]for r in z])for z in logs[1:]})==1
        assert [r["auxiliary"]for r in logs[2]]==[r["auxiliary"]for r in logs[3]]
        print("ANTIPHON replay",i,10,sum(r["pieces"]+r["terms"]for r in logs[0]),flush=True)


if __name__=="__main__":
    setup()
    phase(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
