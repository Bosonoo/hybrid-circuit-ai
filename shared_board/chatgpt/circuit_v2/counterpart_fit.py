"""COUNTERPART. Preserve total word counts and class counts, change the combinations."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import counterpart_cases as t
import quilt_fit as f
from quilt_fit import torch,cell,base,pin,guard,checkpoint,snapshot,fingerprint,sha,save,read
from counterpart_cases import w,ARMS,CONDITIONS,FIT,STEPS,LR

EXTRA=dict.fromkeys(ARMS,0)
TEST="1ce106d5744fa2bf39eaaac792bd1e13e5786858a5aaafd0dfc8f489bbb6940b"
LESSONS=(("300ebbe01cb20e84bde58e3a09ce62563ca187f64845773106a64c7f874533ea","6ece98faec0028f665a497f6a7e39a687e757e9cd8a74d52208c603fcab4040c"),
         ("1a842d7c4d1d73b841acbecc36200bd117f897069176fe3bd3bfa0988ca8eaee","05f39058c1870562c4e11aa239ddec0fc17f544a3f09ccbf05e9b59628a84875"),
         ("0f10681f334dc007d0bc45005f1afa547c6d5e087e9fd86a0cdc0bd30342936c","2e6eb71d49cd91208543910e713a303fe919d85128252ac13a083c28738cd21a"))


def code():
    return {**f.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                          ("watchword_cases","topsail_cases","counterpart_cases","counterpart_fit","wordbridge_cases","twinlock_cases")}}


def path(home,i,arm,course):
    assert i in (1,2,3)and home.is_dir()and arm in ARMS and course in CONDITIONS
    d=home/"v2counterpart28"/str(i)/arm/course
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
    assert values.shape==(t.PER+64,valid.shape[1],40)and values.isfinite().all()
    assert not values.requires_grad and valid.dtype==torch.bool
    assert (pos<=valid.sum(1)).all()
    return ((values,valid),target,pos,*quality)


class Packet:
    """One common padded representation, one arm selected per fit."""
    def __init__(self,material,arm):
        self.material=material
        n=t.t.PER
        self.rows=torch.tensor([*range(n),*range(n+arm*64,n+arm*64+64)])
        assert len(self.rows)==t.PER

    def __getitem__(self,step):
        (x,mask),y,z,*quality=self.material[step]
        k=self.rows
        return ((x[k],mask[k]),y[k],z[k],*quality)


def records(floor,s,i):
    work=list(w.course(i))
    assert pin(work)==f.LESSONS[i-1]and f.DECK==w.manifest()and t.stamp()==TEST
    additions=[]
    for j in range(t.COUNT):
        narrow,cross=t.make(i,j)
        assert t.support(narrow)==t.support(cross)
        assert [(p,y,z)for p,q,y,z in narrow]==[(p,y,z)for p,q,y,z in cross]
        additions.append(t.t.batch(i,j)+narrow+cross)
    for n in (0,1):
        assert pin([b[:-128]+b[-128+n*64:][:64]for b in additions])==LESSONS[i-1][n]
    previous={line for _,b in work for cards,q,y,z in b for line in (*cards,q)}
    practice={line for b in additions for cards,q,y,z in b for line in (*cards,q)}
    assert not (previous|practice)&{line for _,_,intro,queries,roles in t.deck()for line in (intro,*queries)}
    for *_,roles in t.deck():
        assert all(len(s.ids(v))<cell.PIECES for v in roles)
    start=fingerprint(floor.state_dict())
    packet=[]
    for lesson,extra in zip(work,additions,strict=True):
        original=f.make(floor,s,lesson)
        batch=combine(floor,s,original,extra)
        (_,valid),act,pos,*_=batch
        assert valid[-128:-64].sum()==valid[-64:].sum()
        assert all(torch.equal(v[-128:-64],v[-64:])for v in (act,pos))
        packet.append(batch)
    assert start==fingerprint(floor.state_dict())
    return {c:Packet(packet,n)for n,c in enumerate(FIT)},dict(i=i,floor=start,embedding=fingerprint(s.body),steps=STEPS,
              order=pin(t.orders(i)),test=TEST,kept=pin(work),code=code(),engine=str(torch.__version__),
              lr=LR,batch=t.PER,clip=1)


def build(home,i,a,course):
    return f.load(home,i,a)


def fit(home,i,a,phase,course,packet,source):
    assert a in ARMS and phase in ("pre","fit")and course in FIT
    start=time.monotonic()
    guard(home,start)
    d=path(home,i,a,course)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    seed=3897632+i*993
    torch.manual_seed(seed)
    model,trained=build(home,i,a,course)
    model.train().requires_grad_(True)
    assert trained["cfg"]["floor"]==source["floor"]and trained["cfg"]["view"]==source["embedding"]
    cfg=dict(source,seed=seed,arm=a,course=course,added=EXTRA[a],tuned=cell.PARAMETERS[a]+EXTRA[a],
             base=trained["rows"][-1]["model"],parent=trained["mark"]["file"],writer=trained["cfg"]["writer"],
             practice=LESSONS[i-1][FIT.index(course)],seen=pin([fingerprint(b)for b in packet]),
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
    print("COUNTERPART",i,a,course,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


def load(home,i,a,course):
    model,parent=build(home,i,a,course)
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
            prior=None
            for arm in FIT:
                sample=packets[arm][0]
                clone,parent=build(home,i,a,arm)
                clone.train().requires_grad_(True)
                startmark=fingerprint(clone.state_dict())
                assert parent["rows"][-1]["model"]==origin
                assert not prior or prior==startmark
                prior=startmark
                old,site=model(*sample[0])
                adjusted,position=clone(*sample[0])
                assert torch.equal(site,position)and torch.equal(old,adjusted)
                rec=f.update(clone,torch.optim.Adam(clone.parameters(),lr=LR,foreach=False),sample)
                assert 0<rec["norm"]<1.e6 and fingerprint(clone.state_dict())!=startmark and clone.command.weight.grad.abs().sum()>0
                assert fingerprint(model.state_dict())==origin
            print("COUNTERPART",i,a,"same words, paired practice",origin[:12],source["test"][:12],flush=True)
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
