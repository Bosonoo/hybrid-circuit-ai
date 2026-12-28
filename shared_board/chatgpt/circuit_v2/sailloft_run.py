"""SAILLOFT. Same recovered language components throughout both families of memory checks."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_fit as arch
import cargo_run as cargo
import sailloft_cell as cell
import farshore_cases as course
from cargo_run import (pa,src,torch,read,save,sha,fingerprint,rows,order,ms,decode,yes,
                       direct,pin,plan,deck,SCENES,TAGS)
from sailloft_cell import MODES
ROOT="v2sailloft28"
TRIALS=[(p,d)for p in ("distant","remote","tide")for d in (4,6)]


def code():
    return dict(previous=pin(cargo.code()),probe=pin(arch.code()),cases=sha(Path(course.__file__)),
                cell=sha(Path(cell.__file__)),run=sha(Path(__file__)))


def place(h,i):
    p=h/ROOT/str(i)
    assert h.resolve()==h and h.is_dir()and p==p.resolve()and i in (1,2,3)
    assert not any((q/".git").exists()for q in (p,*p.parents))
    return p


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def state(stack,head,part,d,rev):
    control,layer,s,reader,keep=stack
    examples=course.block(part,d)
    messages=[s.lines(v)for v in zip(*(r[0]for r in examples),strict=True)]
    n=len(examples)
    assert n==96
    initial=control.initial(n)
    subject=src.cell.inherited.empty(initial)
    blank=initial.new_zeros(n,64,64)
    original=fingerprint((initial,subject,blank))
    result={}
    for mode in order(MODES,rev):
        f=control if mode in ("current","four")else keep
        before=initial
        prior=subject
        reg=blank
        # No names, routes, target lengths or scenario IDs enter this operation.
        for seen in messages:
            data,reg,_=cell.step(f,layer,reader,before,seen,prior,reg,mode)
            before=data[0]
            prior=data[3]
        assert original==fingerprint((initial,subject,blank))
        assert before.isfinite().all()and before.abs().max()<=1.
        assert torch.equal(before[::2],before[1::2])
        # Examiner only from here. Directly ask from the stated address.
        snapshot=fingerprint((before,reg,prior))
        key=cell.key(s.lines([r[2][0]for r in examples])).squeeze(1)
        assert key.shape==(n,64)
        test=[course.ABSENT[(j+3*d)%len(course.ABSENT)]for j in range(n)]
        assert all(k not in course.w.w.WORD.findall(" ".join(r[0]))for k,r in zip(test,examples,strict=True))
        shadow=cell.key(s.lines(test)).squeeze(1)
        def trace(q):
            tape=arch.cell.chain(before,q)
            quality=head.quality(arch.cell.features(tape))
            assert quality.isfinite().all()
            cnt=(quality>0.).long().cumprod(1).sum(1)
            return tape,cnt
        tape,cnt=trace(key)
        _,false=trace(shadow)
        names=arch.base.lab.decode(f,tape)
        goals=torch.stack([s.desired([r[2][k]for r in examples])for k in range(1,d+1)],1)
        right=arch.base.lab.success(names[:,:d],goals)
        assert right.shape==(n,d)and snapshot==fingerprint((before,reg,prior))
        stats=[]
        for j in range(n):
            stats.append(dict(first=int(right[j,0]),final=int(right[j,-1]),links=int(right[j].sum()),
                     mask=sum(int(v)<<k for k,v in enumerate(right[j])),count=int(cnt[j]),
                     all=int(right[j].all()and cnt[j]==d),unknown=int(false[j]),reply=pin(names[j].tolist())))
        result[mode]=dict(snapshot=snapshot,records=stats)
    return result


def visit(stack,b,p,old,rev):
    control,layer,s,reader,keep=stack
    lines,roles=zip(*(plan(t,p)for t in b),strict=True)
    first,other=zip(*roles,strict=True)
    assert all(lines[j][-1]==lines[j^2][-1]and first[j^2]==other[j]for j in range(len(b)))
    frames=[s.lines(list(group))for group in zip(*lines,strict=True)]
    last=s.lines([v[7]for v in b])
    bank=control.initial(len(b))
    subject=src.cell.inherited.empty(bank)
    saved={};activity={}
    for m in order(MODES,rev):
        f=control if m in ("current","four")else keep
        reg=bank.new_zeros(len(b),64,64)
        initial=(bank,subject,reg)
        untouched=fingerprint(initial)
        def step(a,seen):
            z,cov,extra=cell.step(f,layer,reader,a[0],seen,a[1],a[2],m)
            assert z[0].isfinite().all()and z[0].abs().max()<=1.00001
            return z,(z[0],z[3],cov),extra
        def touch(state,r):
            return direct(f,s,state[0],r)[:,1:].all(1)
        current=initial
        stage={}
        cuts=[]
        for t,frame in enumerate(frames[:-1]):
            rec,current,amount=step(current,frame)
            cuts.append(src.active(rec)[:,0]if t==0 else rec[-1][5][:,0]>0)
            if t==0:opening=fingerprint(current[:2])
            stage[t]=amount
        anchor=fingerprint(current[:2]);full=fingerprint(current)
        x,post,_=step(current,frames[-1])
        signature=fingerprint(post[:2]);live=fingerprint(post)
        following,done,_=step(post,last)
        end=fingerprint(done[:2])
        assert fingerprint(initial)==untouched and fingerprint(current)==full and fingerprint(post)==live
        # Only after all ordinary outcomes. Do not return the bank to the live history.
        donor=(current[0][torch.arange(len(b))^2],current[1],current[2][torch.arange(len(b))^2])
        alt,_,_=step(donor,frames[-1])
        assert fingerprint(current)==full
        spell=decode(s,x[1][0])
        correct=yes(s,spell,first)
        got=correct.all(1)
        opposite=yes(s,spell,other).all(1)
        swapped=yes(s,decode(s,alt[1][0]),other).all(1)
        later=yes(s,decode(s,following[1][0]),other)[:,2]
        address=touch(current,first)&touch(current,other)
        bad=torch.stack(cuts+[src.active(following)[:,0]]).any(0)
        stale=yes(s,spell,[q[6][0]for q in b]).all(1)&~got
        if p=="revision":stale=opposite
        if p in ("dual","bothlate"):stale=stale|opposite|yes(s,spell,[q[6][1]for q in b]).all(1)
        row=dict(tool=correct[:,0],actor=correct[:,1],site=correct[:,2],internal=got,other=opposite,
                 whole=got&later&~bad,later=later,swap=swapped,both=got&swapped,address=address,
                 readable=x[-1][5][:,0]>0,stale=stale,bad=bad)
        assert set(row)==set(TAGS)
        if m=="current":
            prior=old["cases"]["register"]
            assert (opening,anchor,signature,end)==tuple(prior[k]for k in ("before","anchor","after","final"))
        entries=[];values=[]
        for j in range(len(b)):
            item=dict(**{k:int(v[j])for k,v in row.items()},prompt=pin(lines[j][1:]),answer=pin(spell[j].tolist()))
            if m=="current":
                assert prior["examples"][j]==item
            entries.append(item)
            values.append([{k:ms(v[j])for k,v in stage[n].items()}for n in range(len(stage))])
        saved[m]=dict(before=opening,anchor=anchor,after=signature,final=end,state=full,examples=entries)
        if m=="current":
            assert saved[m]==prior and values==old["activity"]["register"]
        activity[m]=pin(values)
    return dict(cases=saved,activity=activity)


def source(h,out,i):
    d=cargo.locate(h,i)
    x,y=[read(d/(v+".json"))for v in ("exam","repeat")]
    rec,=[r for r in rows("runs","cargo")if r["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==rec["exam"]
    assert sha(d/"repeat.json")==rec["repeat"]and z["cfg"]["files"]==cargo.code()
    assert rec["deck"]==cargo.seal()==cargo.SCHEDULE
    old=dict(zip([(p,j)for p in SCENES for j in range(48,96,12)],z["data"],strict=True))
    first,meta=pa.old.source(h,out,i)
    model,info=pa.update.load(h,i,"full_range",first[-1])
    assert fingerprint(model.state_dict())==rec["model"]and pin(meta)==rec["source"]
    raw,s=arch.base.load_base(h,i)
    layer,_,_=arch.base.load(h,i,"keep",raw)
    examiner,fit=arch.load(h,i,"rc")
    prev,=[v for v in rows("fits","archwayr")if v["seed"]==i and v["arm"]=="rc"]
    assert fingerprint(examiner.state_dict())==prev["model"]and fit["mark"]["file"]==prev["final"]
    assert fingerprint(layer.state_dict())==prev["floor"]
    surface=first[2]
    assert all(torch.equal(getattr(s,k),getattr(surface,k))for k in ("key","body","book"))
    assert all(torch.equal(w,q)for w,q in zip(surface.lines(["Take the lamp."]),s.lines(["Take the lamp."]),strict=True))
    return (*first[:-1],model,layer),examiner,old,dict(receiver=rec["model"],current=fingerprint(first[0].state_dict()),
       material=info["mark"]["file"],source=pin(meta),parent=rec["exam"],keep=prev["floor"],echo=prev["model"])


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    p=place(h,i)
    p.mkdir(exist_ok=True,parents=True)
    guard(h,t)
    reverse=phase=="repeat"
    stack,head,old,stats=source(h,out,i)
    cfg=dict(seed=i,code=code(),deck=course.manifest(),earlier=cargo.seal(),engine=str(torch.__version__),**stats)
    path=p/(phase+".json")
    if path.exists():
        r=read(path)
        assert r["proof"]["cfg"]==cfg and pin(r["proof"])==r["stamp"]
        if reverse:assert r["proof"]==read(p/"exam.json")["proof"]
        return
    tasks=[(c,j)for c in SCENES for j in range(48,96,12)]
    data={};checks={}
    models=[*stack[:2],*stack[3:],head]
    start=fingerprint(tuple(r.state_dict()for r in models))
    for key in order(TRIALS+tasks,reverse):
        name,j=key
        if key in TRIALS:checks[key]=state(stack,head,name,j,reverse)
        else:data[key]=visit(stack,deck()[j:j+12],name,old[key],reverse)
        if not (len(checks)+len(data))%20:
            guard(h,t)
            print("SAILLOFT",i,phase,len(checks),len(data),round(time.monotonic()-t,1),flush=True)
    assert start==fingerprint(tuple(r.state_dict()for r in models))
    proof=dict(cfg=cfg,relations=[checks[k]for k in TRIALS],data=[data[k]for k in tasks])
    if reverse:assert proof==read(p/"exam.json")["proof"]
    guard(h,t)
    save(path,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    pa.fit.setup()
    assert course.manifest()=="3e9ca9c4971b4f51914b534dce8fee1a31bc671979565bd09e5210bb1fbb7cf7"
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
