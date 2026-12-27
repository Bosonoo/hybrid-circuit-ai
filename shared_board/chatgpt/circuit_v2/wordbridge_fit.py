"""WORDBRIDGE. Same QUILT reader, matched practice, no new parameters."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_cases as t
import quilt_fit as f
from quilt_fit import torch,cell,base,pin,guard,checkpoint,snapshot,fingerprint,sha,save,read
from wordbridge_cases import w,ARMS,CONDITIONS,FIT,STEPS,LR

TEST="03133198ee880af9d85d736fbfda87873818c1bca1ff0b411bf6a6c04c11b416"
LESSONS=(
    ("4804e2b7f55f08704089efa95486e01586c03e32c06cf09ab5dc12c2cb2cecd8",
     "b1284a37123181c777f8196f227dcd2523b55077d50961af778e8dc51f6247c2"),
    ("9067d844d0bb59e81ad9402a38ffc3246c4bcdeae47e13779bbeb02631d492f1",
     "81867d6b56231a0b2e775f50f807365d3f83eb31b30e5991370dbd8f7d69623c"),
    ("f4a73bbe54116c36a3469878fc8caa9cbab8631138f8dd39df2ff786de9c374d",
     "1d3c80e066585ff01ab338444bee610ecba44716f67d3ddc74d07eadb47ad82c"))


def code():
    return {**f.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                          ("wordbridge_cases","wordbridge_fit","twinlock_cases")}}


def path(home,i,arm,course):
    assert i in (1,2,3)and home.is_dir()and arm in ARMS and course in CONDITIONS
    d=home/"v2wordbridge27"/str(i)/arm/course
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


@torch.no_grad()
def combine(floor,s,old,lesson):
    (x,mask),act,at,*quality=old
    accounts,lines,roles,sites=zip(*lesson,strict=True)
    before=f.old.book(floor,s,accounts)[-1]
    raw=s.lines(lines)
    new=cell.observe(raw,floor.activity(raw)[0],before)
    def join(u,v):
        width=max(u.shape[1],v.shape[1])
        z=u.new_zeros(len(u)+len(v),width,*u.shape[2:])
        z[:len(u),:u.shape[1]]=u
        z[len(u):,:v.shape[1]]=v
        return z
    values=join(x,new)
    valid=join(mask,raw[2])
    target=torch.cat((act,torch.tensor(roles)))
    pos=torch.cat((at,torch.tensor(sites)))
    assert values.shape==(112,valid.shape[1],40)and values.isfinite().all()
    assert not values.requires_grad and valid.dtype==torch.bool
    assert (pos<=valid.sum(1)).all()
    return ((values,valid),target,pos,*quality)


def matched(one,two):
    (x,v),*p=one
    (y,u),*q=two
    assert all(torch.equal(a,b)for a,b in zip(p,q,strict=True))
    assert torch.equal(x[:80],y[:80])and torch.equal(v,u)
    changed=(x!=y).any(-1)
    assert changed.any(1).sum()==16
    assert not changed[~v].any()
    # Even the positional cues and words at the selected address must match.
    pos=p[1]-1
    named=pos.ge(0)
    row=torch.arange(len(pos))[named]
    assert torch.equal(x[row,pos[named]],y[row,pos[named]])


def records(floor,s,i):
    work=list(w.course(i))
    assert pin(work)==f.LESSONS[i-1]and f.DECK==w.manifest()
    old=work[:t.COUNT]
    training=[[t.batch(i,j,a=="independent")for j in range(t.COUNT)]for a in FIT]
    assert tuple(map(pin,training))==LESSONS[i-1]and pin(t.deck())==TEST
    # Check for exact wording leakage even from the previous full course.
    earlier={line for _,batch in work for _,line,y,z in batch}
    assert not earlier.intersection(line for *_,msgs in t.deck()for line in msgs)
    start=fingerprint(floor.state_dict())
    packet={a:[]for a in FIT}
    for j,lesson in enumerate(old):
        original=f.make(floor,s,lesson)
        for a,added in zip(FIT,training,strict=True):
            packet[a].append(combine(floor,s,original,added[j]))
        matched(*(packet[a][-1]for a in FIT))
    assert start==fingerprint(floor.state_dict())
    return packet,dict(i=i,floor=start,embedding=fingerprint(s.body),steps=STEPS,order=pin(t.orders(i)),
             test=TEST,kept=pin(old),code=code(),engine=str(torch.__version__),lr=LR,batch=112,clip=1)


def fit(home,i,a,phase,course,packet,source):
    assert a in ARMS and phase in ("pre","fit")and course in FIT
    start=time.monotonic()
    guard(home,start)
    d=path(home,i,a,course)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    seed=2577412+i*993
    torch.manual_seed(seed)
    model,trained=f.load(home,i,a)
    model.train().requires_grad_(True)
    assert trained["cfg"]["floor"]==source["floor"]and trained["cfg"]["view"]==source["embedding"]
    cfg=dict(source,seed=seed,arm=a,course=course,added=0,tuned=cell.PARAMETERS[a],
             parent=trained["mark"]["file"],writer=trained["cfg"]["writer"],
             practice=LESSONS[i-1][FIT.index(course)],seen=fingerprint(packet),
             first=fingerprint(model.state_dict()))
    opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
    early=phase=="pre"
    if dest.exists():
        obj=read(dest)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,obj["mark"])
        return
    order=t.orders(i)
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else STEPS+1):
        record=f.update(model,opt,packet[order[j-1]])
        record.update(j=j,index=order[j-1])
        if j in (1,100,STEPS)or 101<=j<=110 or j%128==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    guard(home,start)
    elapsed=time.monotonic()-start
    save(dest,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("WORDBRIDGE",i,a,course,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


def load(home,i,a,course):
    model,parent=f.load(home,i,a)
    if course=="frozen":return model,parent
    d=path(home,i,a,course)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["i"]==i and cfg["course"]==course
    assert cfg["code"]==code()and cfg["test"]==TEST and end["replay"]==10
    assert cfg["writer"]==parent["cfg"]["writer"]and cfg["parent"]==parent["mark"]["file"]
    assert cfg["first"]==fingerprint(model.state_dict())and cfg["practice"]==LESSONS[i-1][FIT.index(course)]
    assert cfg["order"]==pin(t.orders(i))and cfg["steps"]==STEPS and cfg["lr"]==LR
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==STEPS and len(pre["rows"])==110 and pre["rows"]==end["rows"][:110]
    for g,j in ((pre,100),(end,STEPS)):
        saved=checkpoint(d,j,cfg,g["mark"])
        assert saved["log"]==pin(g["rows"][:j])and fingerprint(saved["net"])==g["rows"][j-1]["model"]
    model.load_state_dict(saved["net"],strict=True)
    assert fingerprint(model.state_dict())!=cfg["first"]
    return model,end


def phase(home,i,key,arms=ARMS):
    start=time.monotonic()
    floor,s=base.load_base(home,i)
    layer=base.load(home,i,"keep",floor)[0]
    packets,source=records(layer,s,i)
    for a in arms:
        if key=="check":
            model,_=f.load(home,i,a)
            origin=fingerprint(model.state_dict())
            for arm in FIT:
                sample=packets[arm][0]
                clone=copy.deepcopy(model).train().requires_grad_(True)
                rec=f.update(clone,torch.optim.Adam(clone.parameters(),lr=LR,foreach=False),sample)
                assert 0<rec["norm"]<1.e6 and fingerprint(clone.state_dict())!=origin
                assert fingerprint(model.state_dict())==origin
            print("WORDBRIDGE",i,a,"matched token counts and targets",origin[:12],source["test"][:12],flush=True)
        else:
            for arm in FIT:fit(home,i,a,key,arm,packets[arm],source)
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:
        bits=tag.split("/")
        assert len(bits)in (1,2)
        phase(Path(sys.argv[1]),int(bits[0]),sys.argv[2],bits[1:]or ARMS)
