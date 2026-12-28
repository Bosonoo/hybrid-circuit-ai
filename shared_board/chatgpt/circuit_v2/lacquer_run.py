"""LACQUER. Hold actual and exchanged histories apart. Same circuit on all messages."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lacquer_cell as cell
from lacquer_cases import MODES,plan,seal,deck,EXTRA,PANELS,TAGS
from inscription_run import (pa,src,torch,read,save,sha,fingerprint,rows,order,ms,decode,yes,
                             direct,pin,reference,DECK,code as lineage)
ROOT="v2lacquer28"
SCHEDULE="48139cbd154e98e0fcf9e30f576105978f43f0513126396b16b9292d99eb6074"


def code():
    return dict(cases=sha(Path(__file__).resolve().with_name("laminate_cases.py")),older=pin(lineage()),run=sha(Path(__file__)),cell=sha(Path(cell.__file__)),
           deck=sha(Path(__file__).resolve().with_name("lacquer_cases.py")))


def locate(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d==d.resolve()and h.is_dir()
    assert not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<2400 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def visit(stack,b,p,old,rev):
    f,layer,s,reader=stack
    lines,roles=zip(*(plan(t,p)for t in b),strict=True)
    first,other=zip(*roles,strict=True)
    assert all(lines[j][-1]==lines[j^2][-1]and first[j^2]==other[j]for j in range(len(b)))
    frames=[s.lines(list(group))for group in zip(*lines,strict=True)]
    last=s.lines([v[7]for v in b])
    bank=f.initial(len(b))
    initial=(bank,src.cell.inherited.empty(bank))
    untouched=fingerprint(initial)
    saved={};activity={}
    for m in order(MODES,rev):
        def step(a,seen):
            z,extra=cell.step(f,layer,reader,a[0],seen,a[1],m)
            assert z[0].isfinite().all()and z[0].abs().max()<=1.00001
            return z,(z[0],z[3]),extra
        def touch(state,r):
            return direct(f,s,state[0],r)[:,1:].all(1)
        current=initial
        stage={}
        cuts=[]
        for t,frame in enumerate(frames[:-1]):
            rec,current,amount=step(current,frame)
            cuts.append(src.active(rec)[:,0]if t==0 else rec[-1][5][:,0]>0)
            if t==0:opening=fingerprint(current)
            stage[t]=amount
        anchor=fingerprint(current)
        x,post,_=step(current,frames[-1])
        signature=fingerprint(post)
        following,done,_=step(post,last)
        end=fingerprint(done)
        assert fingerprint(initial)==untouched and fingerprint(current)==anchor and fingerprint(post)==signature
        # Only after all ordinary outcomes. Do not return the bank to the live history.
        donor=(current[0][torch.arange(len(b))^2],current[1])
        alt,_,_=step(donor,frames[-1])
        assert fingerprint(current)==anchor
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
        if old and m=="normal":
            assert (opening,anchor,signature,end)==tuple(old[k]for k in ("before","anchor","after","final"))
        entries=[];values=[]
        for j in range(len(b)):
            item=dict(**{k:int(v[j])for k,v in row.items()},prompt=pin(lines[j][1:]),answer=pin(spell[j].tolist()))
            if old and m=="normal":
                expected=old["arms"]["knee"][j]
                assert all(expected[k]==v for k,v in item.items()if k in expected)
            entries.append(item)
            values.append([{k:ms(v[j])for k,v in stage[n].items()}for n in range(len(stage))])
        saved[m]=dict(before=opening,anchor=anchor,after=signature,final=end,examples=entries)
        activity[m]=values
    return dict(cases=saved,activity=activity)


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
    assert z["cfg"]["parent"]==log["mark"]["file"]and z["cfg"]["deck"]==DECK and digest==z["cfg"]["model"]
    cfg=dict(seed=i,model=digest,reference=pin(z),source=pin(meta),deck=SCHEDULE,files=code(),engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    result={}
    tasks=[(p,j)for p in EXTRA for j in range(48,96,12)]
    for p,j in order(tasks,rev):
        result[p,j]=visit((*src0[:-1],model),deck()[j:j+12],p,old.get((p,j)),rev)
        if len(result)%25==0:
            guard(h,start)
            print("LACQUER",i,phase,len(result),round(time.monotonic()-start,1),flush=True)
    assert fingerprint(model.state_dict())==digest
    proof=dict(cfg=cfg,data=[result[k]for k in tasks])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,start)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start))


if __name__=="__main__":
    pa.fit.setup()
    assert seal()==SCHEDULE
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
