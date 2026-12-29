"""FOURFOLD. Practise on each combination of a live and a competing command."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_material as x
from fourfold_material import (folder,guard,pin,read,save,sha,setup,fingerprint,torch,ARMS,old,origin)
import seesaw_fit as prior
from seesaw_fit import cell,F,stream,snapshot,checkpoint,STATES,STEPS


import contralto_fit as earlier


def signed(logits,arm):
    if arm not in ("equal","shift"):return logits.new_zeros(())
    # HALVES of the same 8-slot packet. Only the two opposed active examples
    # in each slot receive the additional loss. Active status never changes.
    leads=(logits[:,0]-logits[:,1]).view(8,4)[:,2:]
    a,b=leads.chunk(2)
    if arm=="shift":b=b.roll(1,0)
    return F.smooth_l1_loss((a-b)*.5,torch.zeros_like(a))


def sample(i,k,round_,arm,data):
    w=round_%2
    mirror=(round_//2)%2
    z,valid=x.select(data[2*k+w],arm,mirror)
    return (z,None,valid),torch.arange(len(valid))%2


def check_exposure(i,record):
    order=stream(i)*4
    assert len(order)==STEPS==4096
    assert [a["batch"]for a in record["rows"]]==order
    assert [a["mirror"]for a in record["rows"]]==[(j//128)%2 for j in range(STEPS)]
    for j in range(0,STEPS,128):
        assert sorted(order[j:j+128])==list(range(128))


def code():
    return dict(source=pin(x.code()),op=sha(Path(cell.__file__)),fit=sha(Path(__file__)),
            reference=sha(Path(prior.__file__)),crossed=pin(earlier.code()))


def config(i,arm,record):
    cfg=record["cfg"]
    assert cfg["seed"]==i and cfg["code"]==x.code() and cfg["data"]==x.LOCK
    return dict(seed=i,arm=arm,code=code(),n=7047,start=cfg["start"],steps=STEPS,
                data=pin(record),order=pin(stream(i)*4),lr=.004,engine=str(torch.__version__))


def place(h,i,arm):
    p=folder(h,i)/arm
    assert arm in ARMS and p.resolve()==p
    p.mkdir(exist_ok=True)
    return p


def fit(h,i,arm,mode,material,record):
    t=time.monotonic()
    guard(folder(h,i),t,10*2**20)
    assert mode in ("pre","fit")
    pre=mode=="pre"
    d=place(h,i,arm)
    cfg=config(i,arm,record)
    dest=d/(mode+".json")
    assert dest.resolve()==dest
    if dest.exists():
        row=read(dest)
        assert cfg==row["cfg"]
        checkpoint(d,100 if pre else STEPS,cfg,row["mark"])
        return
    m=cell.create(i,'middlecov').train()
    assert cfg["start"]==fingerprint(m.state_dict())
    opt=torch.optim.Adam(m.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        q=checkpoint(d,100,cfg,early["mark"])
        m.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        log=early["rows"][:100]
        assert q["log"]==pin(log)and fingerprint(opt.state_dict())==log[-1]["optimizer"]
    order=stream(i)*4
    assert len(order)==STEPS and cfg["order"]==pin(order)
    for j in range(len(log)+1,111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        batch,y=sample(i,k,(j-1)//128,arm,material)
        assert len(y)==32 and y.bincount().tolist()==[16,16]
        opt.zero_grad(set_to_none=True)
        logits=m(batch)[0]
        target=F.nll_loss(logits,y)
        helper=signed(logits,arm)
        loss=target+.05*helper
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        hit=logits.detach().argmax(1)==y
        row=dict(step=j,batch=k,mirror=flip,words=int(batch[2].sum()),loss=round(float(loss.detach())*1.e6),
                 nll=round(float(target.detach())*1.e6),change=round(float(helper.detach())*1.e6),
                 norm=round(float(norm)*1.e6),correct=int(hit.sum()),groups=int(hit.view(8,4).all(1).sum()))
        if 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(m.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(folder(h,i),t,10*2**20)
        if not pre and j<=110:assert row==early["rows"][j-1]
        log.append(row)
        if j in (100,*STATES):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=m.state_dict(),opt=opt.state_dict(),log=pin(log)))
            if j==STATES[0]:mid=mark
        if j%1024==0:
            print("FOURFOLD fit",i,arm,j,sum(z["groups"]for z in log[-128:]),round(time.monotonic()-t,1),flush=True)
    guard(folder(h,i),t,10*2**20)
    save(dest,dict(cfg=cfg,rows=log,mark=mark,seconds=time.monotonic()-t,middle=None if pre else mid,
                   replay=0 if pre else 10))


def load(h,i,arm,record):
    d=place(h,i,arm)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=config(i,arm,record)
    assert cfg==x["cfg"]==y["cfg"]and y["replay"]==10 and x["rows"]==y["rows"][:110]
    assert len(x["rows"])==110 and len(y["rows"])==STEPS
    models={}
    for j,mark in zip((100,*STATES),(x["mark"],y["middle"],y["mark"]),strict=True):
        q=checkpoint(d,j,cfg,mark)
        assert q["log"]==pin(y["rows"][:j])
        assert fingerprint(q["net"])==y["rows"][j-1]["model"]
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
        m=cell.create(i,'middlecov')
        m.load_state_dict(q["net"],strict=True)
        assert fingerprint(m.state_dict())==y["rows"][j-1]["model"]
        if j in STATES:models[j]=m.eval().requires_grad_(False)
    return models,y


def weights(h,i):
    data=read(folder(h,i)/"material.json")
    assert data["cfg"]==origin(h,i)
    root=read(earlier.folder(h,i)/"material.json")
    assert pin(root["cfg"])==data["cfg"]["parent"]
    model,y=earlier.load(h,i,"crossed",root)
    check_exposure(i,y)
    result={"crossed":model[STEPS]}
    records={"crossed":y}
    for a in ARMS:
        checkpoints,r=load(h,i,a,data)
        check_exposure(i,r)
        result[a]=checkpoints[STEPS]
        records[a]=r
    assert {r["cfg"]["start"]for r in records.values()}=={data["cfg"]["start"]}
    words=lambda t,j:sum(e["words"]for e in t["rows"][j:j+512])
    for j in range(0,STEPS,512):
        assert len({words(t,j)for t in records.values()})==1
    assert len({pin([v["words"]for v in records[a]["rows"]])for a in ARMS[1:]})==1
    return result,records


def phase(h,i,mode):
    material,metadata=x.training(h,i)
    # Index arrays are keyed by (course, phase), so use a canonical order.
    def signature():
        return fingerprint([(z,v,list(order.values()))for z,v,order in material])
    fixed=signature()
    for a in ARMS:
        fit(h,i,a,mode,material,metadata)
        assert signature()==fixed
    del material
    gc.collect()
    if mode=="fit":
        models,records=weights(h,i)
        print("FOURFOLD restart and exposure",i,10,len(models),STEPS*32,
              sum(r["words"]for r in records["crossed"]["rows"]),flush=True)


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
