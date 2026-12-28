"""INSCRIPTION. Examiner-only cuts at a single message. Future questions never choose a write."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placardr_run as prev
import pavilion_cell as actor
from switchplate_run import direct
from sparekey_cell import key,deposit
from placardr_run import (pa,src,torch,read,save,sha,fingerprint,base,rows,order,ms,decode,yes,DECK)
from inscription_counts import MODES,PANELS,pin,c
ROOT="v2inscription28"


def code():
    return dict(previous=sha(Path(prev.__file__)),files=pin(pa.code()),
                run=sha(Path(__file__)),cell=sha(Path(actor.__file__)),reader=sha(Path(prev.cell.__file__)))


def locate(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d==d.resolve()and h.is_dir()
    assert not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<2400 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def reference(h,i):
    d=prev.place(h,i)
    x,y=(read(d/(k+".json"))for k in ("exam","repeat"))
    ref,=[v for v in rows("runs","placardr")if v["seed"]==i]
    z=x["proof"];cfg=z["cfg"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==ref["exam"]
    assert ref["repeat"]==sha(d/"repeat.json")and cfg["model"]==ref["model"]
    assert cfg["files"]==[sha(Path(k.__file__))for k in (prev,prev.cell,c)]
    tasks=[(p,j)for p in c.PANELS for j in range(48,96,12)]
    return z,dict(zip(tasks,z["cases"],strict=True))


def corners(stack,old,shown):
    floor,layer,s,reader=stack
    seen=s.lines(shown)
    demo,log,telemetry=prev.cell.site.step(floor,layer,reader,old[0],seen,old[1],"site")
    primary,_,_,_,_,posted=log
    held=demo[-1][6]
    mass=demo[2][0].sum(-1).clamp(0.,1.)
    a=key(seen)
    pressure=((a@a.transpose(1,2)).clamp(0.,1.).square().square()*mass[:,None,:]).amax(2)
    attenuated=posted*(1.-(1.-held)*pressure)[:,:,None]
    assert torch.equal(demo[0],deposit(primary,seen,attenuated))
    assert torch.equal(telemetry["kept"],attenuated.sum((1,2)))
    # Only these last four controls reference the two locations. No question or desired tool.
    gold=torch.zeros_like(attenuated)
    for j,line in enumerate(shown):
        edges=c.exercise.labels((line,"",c.exercise.world.c.CANCEL,None,()))[-1]
        assert len(edges)==len(set(edges))==2
        for src0,dst in edges:gold[j,src0,dst]=1.
    correct=(attenuated*gold).sum((1,2))
    raw=(posted*gold).sum((1,2))
    lower=attenuated.masked_fill(~gold.bool(),2.).flatten(1).amin(1)
    audit=dict(primary=mass.amax(1),press=pressure.amax(1),hold=held[:,0],raw=raw,
        raw_other=(posted*(1.-gold)).sum((1,2)),direct=correct,direct_other=(attenuated*(1.-gold)).sum((1,2)),
        minimum=lower)
    records=[dict(**{k:ms(v[j])for k,v in audit.items()},strong=int(lower[j]>.5))for j in range(len(shown))]
    banks=dict(normal=demo[0],protect=deposit(old[0],seen,attenuated),open=deposit(primary,seen,posted),
             both=deposit(old[0],seen,posted),primary=primary,none=old[0],prune=deposit(primary,seen,attenuated*gold),
             prune_protected=deposit(old[0],seen,attenuated*gold),exact=deposit(primary,seen,gold),
             exact_protected=deposit(old[0],seen,gold))
    assert tuple(banks)==MODES
    assert all(q.abs().max()<=1.00001 for q in banks.values())
    return demo,records,banks


def one(stack,batch,p,ref,rev):
    floor,layer,s,reader=stack
    def say(state,features):
        r=actor.edge(floor,layer,reader,state[0],features,state[1])
        return r,(r[0],r[3])
    bank=floor.initial(len(batch))
    opening,old=say((bank,src.cell.inherited.empty(bank)),s.lines([t[5]for t in batch]))
    assert fingerprint(old)==ref["before"]
    prompts=[c.ask(t,p)for t in batch]
    shown=[v[0]for v in prompts]
    demo,records,banks=corners(stack,old,shown)
    assert fingerprint((demo[0],demo[3]))==ref["anchor"]
    first=[t[6][0]for t in batch];other=[t[6][1]for t in batch]
    actual=[v[1]for v in prompts]
    assert all(len(v)==2 and actual[j]==actual[j^2]and first[j]==other[j^2]for j,v in enumerate(prompts))
    asks=s.lines(actual)
    next_question=s.lines([z[7]for z in batch])
    def spelling(value,r):return yes(s,decode(s,value[1][0]),r)
    def correct(v):return direct(floor,s,v,first)[:,1:].all(1)&direct(floor,s,v,other)[:,1:].all(1)
    before=correct(old[0])
    history={}
    for m in order(MODES,rev):
        prior=banks[m],demo[3]
        entry=fingerprint(prior)
        x,post=say(prior,asks)
        after=fingerprint(post)
        later,final=say(post,next_question)
        end=fingerprint(final)
        donor=(banks[m][torch.arange(len(batch))^2],demo[3])
        alt,_=say(donor,asks)
        assert fingerprint(prior)==entry and fingerprint(post)==after
        actor1=direct(floor,s,banks[m],first)[:,1:].all(1)
        actor2=direct(floor,s,banks[m],other)[:,1:].all(1)
        exact=decode(s,x[1][0])
        triple=yes(s,exact,first)
        ok=triple.all(1)
        late=spelling(later,other)[:,2]
        swap=spelling(alt,other).all(1)
        good=ok&late&~src.active(opening)[:,0]&~src.active(later)[:,0]&(demo[-1][5][:,0]<=0.)
        metrics=dict(tool=triple[:,0],actor=triple[:,1],site=triple[:,2],internal=ok,other=yes(s,exact,other).all(1),
                 swap=swap,joint=ok&swap,later=late,whole=good,cast=actor1,opposite=actor2,
                 address=actor1&actor2,survives=before&actor1&actor2,previous=before)
        values=[dict(**{k:int(v[j])for k,v in metrics.items()},answer=pin(exact[j].tolist()))for j in range(len(batch))]
        if m=="normal":
            assert entry==ref["anchor"]and after==ref["after"]and end==ref["final"]
            for z,v in zip(values,ref["arms"]["knee"],strict=True):
                assert all(v[k]==z[k]for k in z if k in v)
        history[m]=dict(anchor=entry,after=after,final=end,values=values)
    assert fingerprint(old)==ref["before"]
    for j,row in enumerate(records):row.update(prompt=pin(prompts[j]))
    return dict(before=ref["before"],anchor=ref["anchor"],signals=records,history=history)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    start=time.monotonic()
    d=locate(h,i)
    d.mkdir(parents=True,exist_ok=True)
    guard(h,start)
    z,old=reference(h,i)
    src0,meta=pa.old.source(h,out,i)
    model,log=pa.update.load(h,i,"full_range",src0[-1])
    digest=fingerprint(model.state_dict())
    assert z["cfg"]["parent"]==log["mark"]["file"]and digest==z["cfg"]["model"]
    cfg=dict(seed=i,model=digest,reference=pin(z),source=pin(meta),deck=DECK,files=code(),engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    result={}
    tasks=[(p,j)for p in PANELS for j in range(48,96,12)]
    for p,j in order(tasks,rev):
        result[p,j]=one((*src0[:-1],model),base.deck()[j:j+12],p,old[p,j],rev)
        if len(result)%20==0:
            guard(h,start)
            print("INSCRIPTION",i,phase,len(result),round(time.monotonic()-start,1),flush=True)
    assert fingerprint(model.state_dict())==digest
    proof=dict(cfg=cfg,data=[result[k]for k in tasks])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,start)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start))


if __name__=="__main__":
    pa.fit.setup()
    assert c.verify()==DECK
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
