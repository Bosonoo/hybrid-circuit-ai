"""ADJOIN. Fit the existing four-way reader to fixed earlier or revised sweeps."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import adjoin_material as data
from adjoin_material import (torch,F,history,old,cases,pin,read,save,sha,setup,fingerprint,
         folder,guard,checkpoint,snapshot,SOURCES,TRAIN,HEADS,STEPS,PARAMS)
RATE=.001


def code():
    return dict(training=sha(Path(__file__)),source=pin(data.code()))


def header(cfg,a,obs):
    return dict(origin=pin(cfg),seed=cfg["seed"],initial=cfg["command"],arm=a,sensor=obs,steps=STEPS,
            params=PARAMS,rate=RATE,clip=1,weight=.25,code=code(),route=cfg["route"],paired=cfg["paired"])


def restore(d,cfg,receipt,k):
    q=checkpoint(d,k,cfg,receipt["marks"][str(k)])
    row=receipt["log"][k-1]
    assert q["log"]==pin(receipt["log"][:k]) and row["step"]==k
    assert fingerprint(q["net"])==row["weights"] and fingerprint(q["opt"])==row["optimizer"]
    return q


def load(h,i,a,cfg):
    assert a in HEADS and i==cfg["seed"]
    m,ref=history.load(h,i,"direct")
    assert fingerprint(m.state_dict())==cfg["command"] and cfg["original"]==pin(ref)
    if a=="original":return m.eval().requires_grad_(False),None
    d=folder(h,i,a)
    pre,fit=[read(d/(p+".json"))for p in ("pre","fit")]
    meta=fit["cfg"]
    assert pre["cfg"]==meta==header(cfg,a,meta["sensor"])
    assert len(pre["log"])==110 and len(fit["log"])==1024 and pre["log"]==fit["log"][:110]
    assert [v["main"]for v in fit["log"]]==history.stream(i)
    assert [v["extra"]for v in fit["log"]]==[r[0]for r in cases.previous.schedule(i)]
    assert pre["marks"]["100"]==fit["marks"]["100"] and fit["replay"]==10
    for k in (100,512,STEPS):q=restore(d,meta,fit,k)
    m.load_state_dict(q["net"],strict=True)
    assert fingerprint(m.state_dict())!=cfg["command"]
    return m.eval().requires_grad_(False),fit


def update(m,opt,group,more,flip):
    opt.zero_grad(set_to_none=True)
    base,p=history.cell.lesson(m,group[flip])
    other,q=history.cell.lesson(m,group[2])
    obs,target=more
    z=m(obs)[0]
    loss=F.nll_loss(z,target)
    total=.375*(base+other)+.25*loss
    assert torch.isfinite(total)
    total.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    assert all(v.grad is not None and v.grad.isfinite().all()for v in m.parameters())
    opt.step()
    hit=z.argmax(1)==target
    value=lambda v:round(float(v.detach())*1.e6)
    return dict(route=p["yes"],mixed=q["yes"],marker=p["marker"],address=p["subject"],
                extra_ok=int(hit.sum()),pairs=int(hit.reshape(-1,2).all(1).sum()),
                loss=value(total),aux=value(loss),base=p["objective"],later=q["objective"],norm=value(norm),
                work=p["pieces"]+q["pieces"]+int(obs[2].sum()),
                labels=pin([q[1].tolist()for q in (group[flip],group[2],more)]))


def fit(h,cfg,a,phase,cache,receipt):
    assert phase in ("pre","fit")
    i=cfg["seed"]
    d=folder(h,i,a)
    t=time.monotonic()
    guard(d,t)
    meta=header(cfg,a,receipt)
    dest=d/(phase+".json")
    assert dest.resolve()==dest
    if dest.exists():
        record=read(dest)
        assert record["cfg"]==meta
        if phase=="fit":load(h,i,a,cfg)
        else:restore(d,meta,record,100)
        return
    torch.manual_seed(7367+97*i)
    m=load(h,i,"original",cfg)[0].train().requires_grad_(True)
    opt=torch.optim.Adam(m.parameters(),lr=RATE,foreach=False)
    marks={}
    logs=[]
    pre=phase=="pre"
    if not pre:
        original=read(d/"pre.json")
        assert original["cfg"]==meta and len(original["log"])==110
        saved=restore(d,meta,original,100)
        m.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        assert fingerprint(m.state_dict())==original["log"][99]["weights"]
        assert fingerprint(opt.state_dict())==original["log"][99]["optimizer"]
        logs.extend(original["log"][:100])
        marks.update(original["marks"])
    routes,extra=cache
    order=history.stream(i)
    additions=cases.previous.schedule(i)
    for j in range(len(logs)+1,111 if pre else STEPS+1):
        main=order[j-1]
        added=additions[j-1][0]
        flip=((j-1)//128)%2
        row=update(m,opt,routes[main],extra[added],flip)
        row.update(step=j,main=main,extra=added,flip=flip)
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(weights=fingerprint(m.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(d,t)
        if j<=110 and not pre:assert row==original["log"][j-1]
        logs.append(row)
        if j in (100,512,STEPS):
            marks[str(j)]=snapshot(d,j,dict(cfg=meta,step=j,log=pin(logs),net=m.state_dict(),opt=opt.state_dict()))
            print("ADJOIN",i,a,j,row["loss"],sum(v["pairs"]for v in logs[-64:]),round(time.monotonic()-t,1),flush=True)
    assert logs[-1]["weights"]!=meta["initial"]
    guard(d,t)
    save(dest,dict(cfg=meta,log=logs,marks=marks,replay=0 if pre else 10,seconds=time.monotonic()-t))


def main(h,i,phase):
    assert phase in ("check","pre","fit")
    d=folder(h,i)
    t=time.monotonic()
    guard(d,t,7200)
    actor,nodes,cfg=data.prepare(h,i)
    isolated=data.new_questions(actor,i,nodes)
    del actor
    material,base=data.memories(h,i,t)
    assert len(isolated)==256 and len(material)==128
    initial=fingerprint((isolated,material))
    shared=[]
    spent=0.
    for s,a in zip(SOURCES,TRAIN,strict=True):
        cache,receipt=data.batch(nodes[s],material,isolated,s=="joint")
        receipt.update(lesson=pin(base),source=initial)
        shared.append(receipt)
        assert time.monotonic()-t-spent<7200
        print("ADJOIN",i,phase,a,receipt["shared"],receipt["delta"],round(time.monotonic()-t-spent,1),flush=True)
        if phase!="check":
            start=time.monotonic()
            fit(h,cfg,a,phase,cache,receipt)
            spent+=time.monotonic()-start
        assert fingerprint(cache)==receipt["features"]
        del cache
    assert fingerprint((isolated,material))==initial
    assert shared[0]["shared"]==shared[1]["shared"]and shared[0]["features"]!=shared[1]["features"]
    assert all(cfg["readers"][s]["net"]==fingerprint(nodes[s].state_dict())for s in SOURCES)
    assert time.monotonic()-t-spent<7200
    if phase=="fit":
        left,right=[load(h,i,a,cfg)[1]for a in TRAIN]
        for k in ("step","main","extra","flip","labels","work"):
            assert [q[k]for q in left["log"]]==[q[k]for q in right["log"]]
        print("ADJOIN",i,"replayed",10,"words",sum(v["work"]for v in left["log"]))


if __name__=="__main__":
    setup()
    main(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
