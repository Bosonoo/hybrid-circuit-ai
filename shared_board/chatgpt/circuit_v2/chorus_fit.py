"""CHORUS. Teach the meaning of the two factors without changing the inference rule."""
from pathlib import Path
from functools import lru_cache
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_cases as lessons
import fourfold_material as x
import fourfold_fit as parent
from fourfold_material import guard,pin,read,save,sha,setup,fingerprint,torch,origin
from fourfold_fit import cell,F,stream,snapshot,checkpoint,STATES,STEPS,check_exposure,sample
from chorus_cases import ARMS
LOCK=dict(held="55dc8bd4dd910e04eadcd48425f6fe0edaff608326a4753193b0eea31ab7431c",
    course=[["44e42af6fd3fc6e2a5eb9781bea56c5074dd365ba5e5bb2b2391b49e57da69d5",8208,8330],
            ["6a34476c146d00c6a9feafc480cb5f2bffc2f24ea1186cf8928bf5aa951bb82e",8260,8180],
            ["c57c55f41087e370381633e7bb6d092dfd90ffb473cf95c9867ae4cc121f108c",8168,8112]])


def folder(h,i):
    d=h/"v2chorus29"/str(i)
    assert i in (1,2,3)and h.is_dir()and h.resolve()==h and d.resolve()==d
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def code():
    assert lessons.audit()==LOCK
    return dict(source=pin(parent.code()),cases=sha(Path(lessons.__file__)),fit=sha(Path(__file__)),
                op=sha(Path(cell.__file__)),design=pin(LOCK))


@lru_cache(maxsize=768)
def spans(i,k,w,mirror):
    sizes,info,v,p=lessons.training(i,k,w,mirror)
    index,offset,length,live,act=torch.tensor(info).T
    return (sizes,index,offset,length,live.float(),act.float(),torch.tensor(v).float(),torch.tensor(p).float())


def teach(m,batch,arm,labels):
    source,_,valid=batch
    expected,ix,t,n,active,reply,shuffled_a,shuffled_b=labels
    assert tuple(valid.sum(1).tolist())==expected
    assert arm in ARMS
    if arm=="permuted":active,reply=shuffled_a,shuffled_b
    # Re-evaluate the existing operands, leaving the scored computation untouched.
    s=28 if arm=="apart"else 24
    z=m.local(source).tanh()*valid.unsqueeze(-1)
    trace=cell.passage(source,valid,m.steps,m.style)[ix,t]
    weight=trace.sum(1,True)
    assert weight.min()>0 and valid[ix,t+n-1].all()
    before=((trace/weight).unsqueeze(-1)*z[ix,:,:4]).sum(1)
    pos=torch.arange(z.shape[1])[None,:]-t[:,None]
    present=((pos>=0)&(pos<n[:,None])).unsqueeze(-1)
    current=(present*z[ix,:,s:s+4]).sum(1)/n[:,None]
    def bce(z,y):
        return F.binary_cross_entropy_with_logits(4*z,y[:,None].expand_as(z))
    a,b=bce(before,active),bce(current,reply)
    helper=(a if arm!="verb"else 0)+(b if arm!="voice"else 0)
    return helper,a,b


def verify_gradient(m,a,b,arm):
    s=28 if arm=="apart"else 24
    norms=[]
    for y,offset in ((a,0),(b,s)):
        grad,=torch.autograd.grad(y,m.local.weight,retain_graph=True)
        assert torch.isfinite(grad).all()
        assert not grad[:offset].count_nonzero() and not grad[offset+4:].count_nonzero()
        norms.append(round(1.e6*float(grad.norm())))
    assert min(norms)>0
    return norms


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
        batch,y=sample(i,k,(j-1)//128,'together',material)
        assert len(y)==32 and y.bincount().tolist()==[16,16]
        opt.zero_grad(set_to_none=True)
        logits=m(batch)[0]
        target=F.nll_loss(logits,y)
        labels=spans(i,k,flip,((j-1)//256)%2)
        helper,a,b=teach(m,batch,arm,labels)
        ga,gb=verify_gradient(m,a,b,arm)if j==1 else (0,0)
        loss=target+.125*helper
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        hit=logits.detach().argmax(1)==y
        row=dict(step=j,batch=k,mirror=flip,words=int(batch[2].sum()),loss=round(float(loss.detach())*1.e6),
                 voice=round(1.e6*float(a.detach())),verb=round(1.e6*float(b.detach())),grad_a=ga,grad_b=gb,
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
            print("CHORUS fit",i,arm,j,sum(z["groups"]for z in log[-128:]),round(time.monotonic()-t,1),flush=True)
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
    data=read(x.folder(h,i)/"material.json")
    assert data["cfg"]==origin(h,i)
    checkpoints,r=parent.load(h,i,"together",data)
    result={"together":checkpoints[STEPS]}
    records={"together":r}
    for a in ARMS:
        checkpoints,record=load(h,i,a,data)
        result[a]=checkpoints[STEPS]
        records[a]=record
    for record in records.values():check_exposure(i,record)
    assert {u["cfg"]["start"]for u in records.values()}=={data["cfg"]["start"]}
    def fields(records,*fields):
        return {pin([tuple(v[f]for f in fields)for v in vals["rows"]])for vals in records.values()}
    assert len(fields(records,"words","batch","mirror"))==1
    assert len({tuple(u["rows"][0][k]for k in ("words","nll","groups","correct"))for u in records.values()})==1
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
        print("CHORUS restart and exposure",i,10,len(models),STEPS*32,
              sum(r["words"]for r in records["together"]["rows"]),flush=True)


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
