"""LETTERHEAD. Free responses, unchanged history and side-effect-free examiner readings."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hawser_run as old
from hawser_run import base,cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,deck,LIMIT,source
import letterhead_cases as example
from letterhead_cases import PANEL,FORMS,ask,event
import treadle_cell as recent
from billfold_cell import key,cell as sw
ROOT="v2letterhead28"
FIX="4d3f1b63109ccb47caa5195e29dad04181ea0de1d8d226e62a369b55319c0713"


def code():
    return dict(parent=pin(old.code()),cell=sha(Path(recent.__file__)),test=sha(Path(example.__file__)),run=sha(Path(__file__)))


def place(h,i):
    p=h/ROOT/str(i)
    assert i in (1,2,3)and p==p.resolve()and h==h.resolve()and h.is_dir()
    assert not any((q/".git").exists()for q in p.parents)
    return p


def direct(t,b,state):
    """Examiner only. Address both effects on the bank BEFORE asking anything."""
    bank=state[1].detach().cpu().clone()
    s=t.surface
    def group(word):
        return tuple(z.cpu()for z in s.lines(word))
    def grade(signal,objects):
        # Spell all three words, with terminal, masked padding, unique winner.
        targets=s.desired([q for u in objects for q in u]).cpu()
        assert targets[:,5:].eq(-100).all()
        y=targets[:,:5].reshape(len(bank),15)
        assert (y==3).sum()==len(bank)*3
        scores=signal@s.book.cpu().T
        i=y.clamp_min(0).unsqueeze(2)
        true=scores.gather(2,i).squeeze(2)
        rival=scores.scatter(2,i,-torch.inf).amax(2)
        gap=(true-rival).masked_fill(y==-100,torch.inf).reshape(len(bank),3,5).amin(2)
        assert torch.isfinite(gap).all()
        return gap
    def raw(titles):
        z=key(group(titles))
        assert z.shape==(len(bank),1,64)
        a=(z@bank)[:,0]
        return sw.apply(None,bank,a),a.norm(dim=1)
    effects=[event(v).result.split()[1]for v in b]
    assert all(r!=effects[j^1]for j,r in enumerate(effects))
    assert torch.equal(bank[::2],bank[1::2])
    right=[u[6][0]for u in b]
    rival=[u[6][1]for u in b]
    sig,mass=raw(effects)
    opposite,_=raw([effects[j^1]for j in range(len(b))])
    assert torch.equal(opposite[::2],sig[1::2])and torch.equal(opposite[1::2],sig[::2])
    original=grade(sig,right)
    other=grade(opposite,rival)
    wrong=grade(sig,rival)
    assert torch.equal(original[::2],other[1::2])and torch.equal(original[1::2],other[::2])
    return dict(yes=original.tolist(),opposite=other.tolist(),wrong=wrong.tolist(),
                norm=mass.tolist(),start=fingerprint(bank))


def free(t,lines,state):
    """Record stop rivalries on the writer's own path without changing a single score."""
    path=[]
    previous=recent.project
    legal=t.allowed.clone()
    assert legal[3]and legal[8:].any()
    legal[3]=False
    def collect(layer,choice,raw,sig):
        z=previous(layer,choice,raw,sig)
        def gap(x):
            return x[:,3]-x.masked_fill(~legal,-torch.inf).amax(1)
        route=choice[:,1]-torch.cat((choice[:,:1],choice[:,2:]),1).amax(1)
        after=z.masked_fill(~t.allowed,-torch.inf)
        path.append(torch.stack((gap(raw),route,gap(z),z.argmax(1),after.argmax(1),raw.argmax(1),
                                 choice.argmax(1)),1))
        return z
    recent.project=collect
    try:reply,now=t.say(lines,state,limit=LIMIT)
    finally:recent.project=previous
    # A primed first decision uses the second projection. The first agrees
    # with the unprimed reference, checked by the original author.
    n=len(reply["tape"]["ids"][0])
    assert len(path)==n+int("prime"in reply)
    trace=torch.stack(path[-n:],1).cpu()
    assert torch.isfinite(trace).all()
    chosen=torch.tensor(reply["tape"]["ids"])
    live=chosen>=0
    for k,field in enumerate((reply["attempt"],chosen,reply["solo"],reply["routes"]),3):
        ref=field if torch.is_tensor(field)else torch.tensor(field)
        assert torch.equal(trace[:,:,k][live].long(),ref[live])
    return reply,now,trace[:,:,:3].masked_fill(~live[:,:,None],0.).tolist()


def study(t,src,rev,watch):
    def order(v):return list(v)[::(-1 if rev else 1)]
    results={}
    for k in order(range(4,8)):
        batch=deck()[12*k:12*k+12]
        cache={():None};seen={};block={}
        for p in order(PANEL):
            reference=src[str(k)][p]
            req=[visit(v,p)[0]for v in batch]
            key0=()
            for line,record in zip(list(zip(*req,strict=True))[:-1],reference["prefix"],strict=True):
                here=(*key0,line)
                if here not in cache:
                    seen[here],cache[here]=t.say(list(line),cache[key0],limit=LIMIT)
                assert seen[here]==record
                key0=here
            anchor=cache[key0]
            stamp=fingerprint(anchor)
            assert stamp==reference["initial"]
            choices={}
            for label in order(FORMS):
                lines=[ask(z,label)for z in batch]
                answer,after,trace=free(t,lines,anchor)
                mark=fingerprint(after)
                later,last=t.say([v[7]for v in batch],after,limit=LIMIT)
                assert stamp==fingerprint(anchor)and mark==fingerprint(after)
                result=dict(output=answer,saved=mark,follow=later,end=fingerprint(last))
                if label=="story":assert all(reference[q]==r for q,r in result.items())
                choices[label]=dict(**result,trace=trace)
                watch()
            examiner=direct(t,batch,anchor)
            assert stamp==fingerprint(anchor)
            block[p]=dict(initial=stamp,choices=choices,examiner=examiner)
        results[str(k)]=block
        print("LETTERHEAD",k,t.clock.ticks,flush=True)
    return results


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and base.seal()==base.DECK and example.seal()==FIX
    rev=phase=="repeat"
    begin=time.monotonic()
    temps=[]
    def watch():
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2**31
        temps.append(fit.guard(h,begin))
    watch()
    x=source(h,i)
    parent,_=base.approved(h,i)
    assert x["cfg"]["parent"]==pin(parent)
    cfg=dict(seed=i,parent=pin(x),model=x["cfg"]["model"],code=code(),deck=FIX,engine=str(torch.__version__))
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    if dest.exists():
        z=read(dest)
        assert z["proof"]["cfg"]==cfg and z["stamp"]==pin(z["proof"])
        if rev:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    t=cell.Writer(base.origin(h,out,i,parent,rev,watch),"register")
    step=t.clock.ticks
    result=study(t,x["data"],rev,watch)
    assert fingerprint(t.net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("LETTERHEAD",i,phase,pin(proof)[:12],proof["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
