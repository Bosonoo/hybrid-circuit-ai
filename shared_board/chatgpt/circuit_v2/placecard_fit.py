"""PLACECARD. Adapt the existing recurrent command and address contacts on weighted pairs."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placecard_cases as cases
import threader2_fit as prior
from threader2_fit import Gate, PARAMETERS, torch, checkpoint, snapshot, F
import ballotbox_cell as vote
from pilothouse_pack import save,read,sha,setup,identity,fingerprint,pin
import pilothouse_pack as writer
from midship_run import grouped
from placecard_cases import STEPS, SETS, TRAIN, ARMS

ROOT="v2placecard29"
RATE=.001
HASH=("5da2ee7372aa1e316f2a128dd58ef28cacff1d965514caa9d0d497b7c4ddfe00",
      "76ef8cdc21436a915b26cbea24af73c55ef1b7098020c05ae0f4ca91f676f7ad",
      "7e8a80a7cd97bc695778f7ec5935c3164ec325ace1d1dae15255c038c1461020")


def code():
    return dict(fit=sha(Path(__file__)),cases=sha(Path(cases.__file__)),
                parent=pin(writer.code()),prior=pin(prior.code()),ballot=sha(Path(vote.__file__)),control=sha(Path(cases.reference.__file__)))


def folder(h,i,arm=""):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3) and arm in ("",*TRAIN)
    q=h/ROOT/str(i)/arm
    assert q.resolve()==q and all(not (a/".git").exists()for a in (q,*q.parents))
    q.mkdir(exist_ok=True,parents=True)
    return q


def guard(d,t,spent=0):
    assert max(time.monotonic()-t,spent)<3600 and shutil.disk_usage(d).free>17*2**30
    root=d.parent if d.name in TRAIN else d
    assert sum(v.stat().st_size for v in root.rglob("*")if v.is_file())<384*2**20


def origin(h,i):
    assert cases.audit(i)==HASH[i-1]
    actor,receipt=grouped(lambda:writer.load(h,i,"joint"))
    net=actor.author.net.threader
    count=sum(p.numel()for p in net.parameters())
    assert isinstance(net,vote.Receiver) and not net.flat and net.vote.arm=="guide"
    assert count==PARAMETERS["rc"]+vote.NEW==28541 and net.layer.kind=="rc" and not net.training
    assert all(not p.requires_grad for p in net.parameters())
    assert pin(cases.practice(i))==prior.LESSONS[i-1]
    r=dict(seed=i,package=receipt["sha"],actor=identity(actor),count=count,steps=STEPS,
           net=fingerprint(net.state_dict()),design=HASH[i-1],engine=str(torch.__version__),
           order=pin(cases.schedule(i)),scripts=grouped(code))
    return actor,r


def packet(actor,i):
    before=identity(actor)
    old=cases.practice(i)
    new=cases.lessons(i)
    batches={}
    surface=actor.author.surface
    for k in range(SETS):
        for half in (0,1):
            # Interleave even/odd to put all 32 original lessons in every pair of epochs.
            rows=old[k][half::2]+new[k]
            x,v,y,z=prior.make(surface,rows)
            assert x.size(0)==32 and x.size(2)==39
            assert v.sum(1).tolist()==[len(cases.pattern.findall(q[0]))for q in rows]
            assert y[17::2].eq(1).all() and (y[16::2]!=1).all()
            assert z[16:].ge(0).sum()==6 and z[:16].ge(0).any()
            batches[k,half]=(x,v,y,z)
    assert identity(actor)==before
    return batches


def targets(arm,y,z):
    assert arm in TRAIN
    labels,subject=y.clone(),z.clone()
    if arm=="permission":labels[16:]=(labels[16:]==1).long()
    if arm!="locate":subject[16:]=-1
    return labels,subject


def update(net,optimizer,data,arm):
    x,v,y,z=data
    labels,subject=targets(arm,y,z)
    optimizer.zero_grad(set_to_none=True)
    action,sites=net(x,v)
    loss1=F.cross_entropy(action,labels)
    loss2=F.cross_entropy(sites,subject,ignore_index=-1)
    loss=loss1+loss2
    assert torch.isfinite(loss)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    optimizer.step()
    mode=action.argmax(1)
    area=sites.argmax(1)
    active=(z[16:]>=0)
    value=lambda u:round(float(u.detach())*1.e6)
    return dict(choice=value(loss1),site=value(loss2),norm=value(norm),words=int(v.sum()),work=v.numel(),
             rehearsal=int((mode[:16]==y[:16]).sum()),primary=int((mode[16:]==y[16:]).sum()),
             authority=int(((mode[16:]==1)==(y[16:]==1)).sum()),
             reference=int(((area[16:]==z[16:])&active).sum()),
             address_count=int(subject.ge(0).sum()),targets=pin([labels.tolist(),subject.tolist()]))


def header(cfg,batch,a):
    return dict(origin=cfg,arm=a,rate=RATE,clip=1,examples=32*STEPS,initial=cfg["net"],practice=batch)


def model(state):
    unit=vote.Receiver(Gate("rc"),vote.Vote("guide"))
    unit.load_state_dict(state,strict=True)
    return unit


def trained(h,i,a,cfg,initial):
    assert a in ARMS and fingerprint(initial)==cfg["net"]
    if a=="joint":return model(initial).eval().requires_grad_(False),None
    d=folder(h,i,a)
    pre,end=[read(d/(name+".json")) for name in ("pre","fit")]
    x=end["cfg"]
    assert pre["cfg"]==x==header(cfg,x["practice"],a)
    assert len(pre["log"])==110 and end["log"][:110]==pre["log"]
    assert len(end["log"])==STEPS and end["replay"]==10
    assert [(r["batch"],r["half"])for r in end["log"]]==cases.schedule(i)
    for p,j in ((pre,100),(end,STEPS)):
        pay=checkpoint(d,j,x,p["mark"])
        assert pay["log"]==pin(p["log"][:j])
        assert fingerprint(pay["net"])==p["log"][j-1]["weights"]
        assert fingerprint(pay["opt"])==p["log"][j-1]["optimizer"]
    return model(pay["net"]).eval().requires_grad_(False),end


def fit(h,i,arm,phase,meta,initial,cache):
    t=time.monotonic()
    d=folder(h,i,arm)
    guard(d,t)
    trial=d/(phase+".json")
    pre=phase=="pre"
    if trial.exists():
        existing=read(trial)
        assert existing["cfg"]==meta
        checkpoint(d,100 if pre else STEPS,meta,existing["mark"])
        return
    order=cases.schedule(i)
    torch.manual_seed(927551+5381*i)
    unit=model(initial).train()
    assert fingerprint(unit.state_dict())==meta["initial"]
    opt=torch.optim.Adam(unit.parameters(),lr=RATE,foreach=False)
    logs=[]
    if not pre:
        old=read(d/"pre.json")
        assert old["cfg"]==meta and len(old["log"])==110
        state=checkpoint(d,100,meta,old["mark"])
        unit.load_state_dict(state["net"],strict=True)
        opt.load_state_dict(state["opt"])
        logs.extend(old["log"][:100])
        assert pin(logs)==state["log"]
    for j in range(len(logs)+1,111 if pre else STEPS+1):
        k,b=order[j-1]
        r=update(unit,opt,cache[k,b],arm)
        r.update(step=j,batch=k,half=b)
        if j<=1 or 100<=j<=110 or j%128==0:
            r.update(weights=fingerprint(unit.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(d,t)
        if not pre and j<=110:assert r==old["log"][j-1]
        logs.append(r)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(cfg=meta,step=j,log=pin(logs),net=unit.state_dict(),opt=opt.state_dict()))
        if j in (100,512,STEPS):
            print("PLACECARD",i,arm,j,r["choice"],r["site"],r["norm"],round(time.monotonic()-t,2),flush=True)
    guard(d,t)
    assert logs[-1]["weights"]!=meta["initial"]
    save(trial,dict(cfg=meta,log=logs,mark=mark,replay=0 if pre else 10,seconds=time.monotonic()-t))


def main(h,i,phase):
    assert phase in ("test","pre","fit")
    t=time.monotonic()
    d=folder(h,i)
    actor,cfg=origin(h,i)
    original=actor.author.net.threader.state_dict()
    assert fingerprint(original)==cfg["net"]==fingerprint(model(original).state_dict())
    data=packet(actor,i)
    signature=fingerprint(list(data.values()))
    assert len(data)==2*SETS
    assert cfg["net"]==fingerprint(original)
    print("PLACECARD",i,"preparation",cfg["count"],signature,round(time.monotonic()-t,2),flush=True)
    x,v,y,z=data[3,0]
    clone=model(original)
    a=actor.author.net.threader(x,v)
    b=clone(x,v)
    assert all(torch.equal(u,w)for u,w in zip(a,b,strict=True))
    assert all(t.data_ptr()!=original[k].data_ptr() for k,t in clone.state_dict().items())
    guard(d,t)
    if phase=="test":return
    del actor,a,b,clone
    for arm in TRAIN:
        fit(h,i,arm,phase,header(cfg,signature,arm),original,data)
    assert fingerprint(list(data.values()))==signature and fingerprint(original)==cfg["net"]
    if phase=="fit":
        out=[trained(h,i,a,cfg,original)[1]for a in TRAIN]
        for key in ("words","work","batch","half"):
            assert len({pin([u[key]for u in r["log"]])for r in out})==1
        print("PLACECARD replay",i,10,sum(u["words"]for u in out[0]["log"]))


if __name__=="__main__":
    setup()
    main(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
