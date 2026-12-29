"""CONTRALTO. Factorial teaching at fixed size with the original word-level examples."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_material as x
from contralto_material import (folder,guard,pin,read,save,sha,setup,fingerprint,torch,ARMS,old,origin)
import seesaw_fit as prior
from seesaw_fit import cell,F,stream,snapshot,checkpoint,STATES,STEPS


def code():
    return dict(source=pin(x.code()),op=sha(Path(cell.__file__)),fit=sha(Path(__file__)),
            reference=sha(Path(prior.__file__)))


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
        batch,y=material[2*k+flip]
        assert len(y)==32 and y.bincount().tolist()==[16,16]
        opt.zero_grad(set_to_none=True)
        logits=m((batch[0],None,batch[1]))[0]
        loss=F.nll_loss(logits,y)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        hit=logits.detach().argmax(1)==y
        row=dict(step=j,batch=k,mirror=flip,words=int(batch[1].sum()),loss=round(float(loss.detach())*1.e6),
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
            print("CONTRALTO fit",i,arm,j,sum(z["groups"]for z in log[-128:]),round(time.monotonic()-t,1),flush=True)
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
    root=read(old.folder(h,i)/"teaching.json")
    assert pin(root)==data["cfg"]["earlier"]
    reference,original=prior.load(h,i,"middlecov",root)
    result={"original":reference[STEPS]}
    records={"original":original}
    for a in ARMS:
        checkpoints,r=load(h,i,a,data)
        result[a]=checkpoints[STEPS]
        records[a]=r
    for key in ("batch","mirror","words"):
        assert len({pin([v[key]for v in trace["rows"]])for trace in records.values()})==1
    assert {r["cfg"]["start"]for r in records.values()}=={data["cfg"]["start"]}
    return result,records


def phase(h,i,mode):
    for a in ARMS:
        material,metadata=x.training(h,i,a)
        fixed=fingerprint(material)
        fit(h,i,a,mode,material,metadata)
        assert fingerprint(material)==fixed
        del material,metadata
        gc.collect()
    if mode=="fit":
        models,records=weights(h,i)
        print("CONTRALTO restart and exposure",i,10,len(models),STEPS*32,
              sum(r["words"]for r in records["original"]["rows"]),flush=True)


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
