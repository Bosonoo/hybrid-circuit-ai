"""BACKSTAY. Preserve the original task and numerically replay both endpoints."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import halyard_run as prior
import backstay_plan as design
from halyard_run import (base,cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,deck,LIMIT,
                         PAIRS,LAYOUT,NAMES,WIDTHS,components)
from backstay_plan import CROSS,lane
ROOT="v2backstay28"


def code():
    return dict(parent=pin(prior.code()),script=sha(Path(__file__)),mask=sha(Path(design.__file__)))


def place(h,i):
    prior.place(h,i)
    d=h/ROOT/str(i)
    assert d.resolve()==d
    return d


def source(h,i):
    d=prior.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    record,=[q for q in rows("runs","halyard")if q["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==record["exam"]==x["stamp"]==y["stamp"]
    assert z["cfg"]["model"]==record["model"]and z["cfg"]["code"]==prior.code()
    assert sha(d/"repeat.json")==record["repeat"]
    ref,secondary=prior.source(h,i)
    assert z["cfg"]["parent"]==pin(ref)and z["cfg"]["control"]==pin(secondary)
    return ref,z


def merge(states,arm):
    base,donor=states
    if arm.startswith("remote_"):donor=base
    layers=components(donor)[0]
    assert layers.shape==(12,15360)
    if arm in design.ROTATED:
        layers=layers[[lane(arm,n)for n in range(12)]]
    before=components(base)[0]
    active=torch.cat([b if CROSS[arm]&(1<<k)else a for k,(a,b)in
                        enumerate(zip(before.split(640,1),layers.split(640,1),strict=True))],1)
    body=torch.cat([active,base[0][:,15360:]],1)
    assert torch.isfinite(body).all()
    return body,*(x.clone()for x in base[1:])


def study(t,src,check,rev,watch):
    assert t.clock.layout==LAYOUT
    def order(v):
        seq=list(v)
        return seq[::-1]if rev else seq
    results={}
    for k in order(range(4,8)):
        batch=deck()[12*k:12*k+12]
        cache={():None}
        star={}
        answers={}
        for r,p in order(PAIRS):
            for panel in order((r,p)):
                old=src[str(k)][panel]
                lines=[visit(z,panel)[0]for z in batch]
                steps=list(zip(*lines,strict=True))
                path=()
                for line,record in zip(steps[:-1],old["prefix"],strict=True):
                    here=(*path,line)
                    if here not in cache:
                        a,state=t.say(list(line),cache[path],limit=LIMIT)
                        cache[here]=state
                        star[here]=(a,fingerprint(state))
                    assert star[here][0]==record
                    path=here
                assert star[path][1]==old["initial"]==fingerprint(cache[path])
                answers[panel]=(cache[path],steps[-1],tuple(tuple(sorted(v))for v in zip(*path,strict=True)))
                watch()
            assert answers[r][1:]==answers[p][1:]
            states=(answers[p][0],answers[r][0])
            cue=list(answers[r][1])

            twins=check[str(k)][r]["arms"]
            assert all(cue[j]==cue[j^2]for j in range(12))
            changes=[(x!=y).sum(1).tolist()for x,y in zip(*map(components,states),strict=True)]
            block={}
            for arm in order(CROSS):
                current=merge(states,arm)
                start=fingerprint(current)
                answer,after=t.say(cue,current,limit=LIMIT)
                saved=fingerprint(after)
                later,last=t.say([v[7]for v in batch],after,limit=LIMIT)
                assert start==fingerprint(current)and saved==fingerprint(after)
                row=dict(initial=start,output=answer,saved=saved,follow=later,end=fingerprint(last))
                if arm in ("remote","layers"):
                    assert twins[arm]==row
                for label in ("output","follow"):
                    before=twins["remote"][label]
                    for q in ("signals","input","drive","prime","mass","read","force","subject","lexical","bank","score","choice"):
                        assert row[label][q]==before[q],q
                block[arm]=row
                watch()
            results.setdefault(str(k),{})[r]=dict(arms=block,different=changes)
        assert all(checksum==fingerprint(cache[path])for path,(_,checksum)in star.items())
        print("BACKSTAY",k,t.clock.ticks,flush=True)
    return results


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and base.seal()==base.DECK
    rev=phase=="repeat"
    begin=time.monotonic()
    temps=[]
    def watch():
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2**31
        temps.append(fit.guard(h,begin))
    watch()
    x,control=source(h,i)
    parent,_=base.approved(h,i)
    assert x["cfg"]["parent"]==pin(parent)
    cfg=dict(seed=i,parent=pin(x),control=pin(control),model=x["cfg"]["model"],code=code(),engine=str(torch.__version__))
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
    result=study(t,x["data"],control["data"],rev,watch)
    assert fingerprint(t.net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("BACKSTAY",i,phase,pin(proof)[:12],proof["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
