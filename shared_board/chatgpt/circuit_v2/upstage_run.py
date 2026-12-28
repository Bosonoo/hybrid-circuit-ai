"""UPSTAGE. The carry intervention has no access to prompt kind, target or future."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import letterhead_run as parent_run
import upstage_cell as trace
import upstage_cases as tuition
from letterhead_run import (base,cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,
       deck,LIMIT,source,example,FIX,PANEL,FORMS,ask)
from halyard_run import LAYOUT
from upstage_cell import ARMS,level,measure
ROOT="v2upstage28"
PRACTICE="ec0be992e57e2f7814bd311bb23ec20d7e743b4dd9aa111fb1b8376a7ca819c9"


def code():
    return dict(parent=pin(parent_run.code()),cell=sha(Path(trace.__file__)),
                course=sha(Path(tuition.__file__)),run=sha(Path(__file__)))


def place(h,i):
    parent_run.place(h,i)
    d=h/ROOT/str(i)
    assert d.resolve()==d
    return d


def reference(h,i):
    d=parent_run.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    record,=[q for q in rows("runs","letterhead")if q["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==record["exam"]==x["stamp"]==y["stamp"]
    assert z["cfg"]["model"]==record["model"]and z["cfg"]["code"]==parent_run.code()
    assert sha(d/"repeat.json")==record["repeat"]
    return z


def order(v,rev):return list(v)[::(-1 if rev else 1)]


def micro(x):return int(round(1.e6*float(x)))


def calibrate(t,rev,watch):
    pairs=tuition.course()
    assert pin(pairs)==PRACTICE
    held={visit(t,p)[0][:-1]for t in deck()[48:]for p in PANEL}
    assert not any(s in held for pair in pairs for s in pair)
    entries={};seen={}
    for k in order(range(4),rev):
        for n in order((0,1),rev):
            state=None
            rows=[]
            for texts in zip(*(v[n]for v in pairs[k*12:(k+1)*12]),strict=True):
                reply,state=t.say(list(texts),state,limit=LIMIT)
                rows.append(pin(reply))
            entries[k,n]=measure(state).clone()
            seen[str((k,n))]=pin(rows)
            watch()
    x,y=[torch.cat([entries[k,n]for k in range(4)])for n in range(2)]
    axis=trace.fit(x,y)
    return axis,dict(direction=fingerprint(axis),examples=pin(seen),size=axis[0].numel()+axis[1].numel(),
                 near=micro(level(x,axis).mean()),far=micro(level(y,axis).mean()),norm=micro(axis[0].norm()))


def say(t,lines,live,axis,arm):
    if live is None:
        after=None
        a=axis[0].new_zeros(len(lines))
        telemetry=a.new_zeros(len(a),5)
    else:
        state,past=live
        after,a,telemetry=trace.advance(state,past,axis,arm)
        if arm=="off":assert torch.equal(after[0],state[0])
    z,s=t.say(lines,after,limit=LIMIT)
    return z,(s,a),telemetry


def stamp(state):
    x,a=state
    return fingerprint(x),fingerprint(a)


def observed(x):
    assert x.isfinite().all()
    return x.double().mul(1.e6).round().long().tolist()


def study(t,axis,src,control,rev,watch):
    results={};axis_hash=fingerprint(axis)
    for k in order(range(4,8),rev):
        b=deck()[12*k:12*k+12]
        block={}
        for arm in order(ARMS,rev):
            cache={():None}
            for p in order(PANEL,rev):
                x=src[str(k)][p]
                ref=control[str(k)][p]
                req=[visit(v,p)[0]for v in b]
                prefix=[];currents=[];key=()
                for line in zip(*(z[:-1]for z in req),strict=True):
                    here=(*key,line)
                    if here not in cache:
                        prior=cache[key][1]if key else None
                        cache[here]=say(t,list(line),prior,axis,arm)
                    row,state,u=cache[here]
                    prefix.append(row)
                    currents.append(u)
                    key=here
                start=stamp(state)
                if arm=="off":assert prefix==x["prefix"]and start[0]==x["initial"]==ref["initial"]
                answers={}
                for label in order(FORMS,rev):
                    query=[ask(q,label)for q in b]
                    answer,next_state,z=say(t,query,state,axis,arm)
                    post=stamp(next_state)
                    later,last,v=say(t,[q[7]for q in b],next_state,axis,arm)
                    assert post==stamp(next_state)and start==stamp(state)
                    final=stamp(last)
                    record=dict(output=answer,follow=later,saved=post[0],end=final[0])
                    if arm=="off":assert all(ref["choices"][label][q]==a for q,a in record.items())
                    answers[label]=dict(**record,mid=post[1],final=final[1],levels=observed(torch.stack((z,v),1)))
                    watch()
                block.setdefault(p,{})[arm]=dict(prefix=prefix,initial=start[0],retained=start[1],
                  trace=observed(torch.stack(currents,1)),choices=answers)
            print("UPSTAGE",k,arm,t.clock.ticks,flush=True)
        results[str(k)]=block
    assert fingerprint(axis)==axis_hash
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
    old=reference(h,i)
    parent,_=base.approved(h,i)
    assert x["cfg"]["parent"]==pin(parent)
    cfg=dict(seed=i,parent=pin(x),model=x["cfg"]["model"],code=code(),deck=FIX,contrast=pin(old),practice=PRACTICE,engine=str(torch.__version__))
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
    assert t.clock.layout==LAYOUT
    axis,summary=calibrate(t,rev,watch)
    warm=t.clock.ticks-step
    result=study(t,axis,x["data"],old["data"],rev,watch)
    assert fingerprint(t.net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step,practice=summary,warm=warm)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("UPSTAGE",i,phase,pin(proof)[:12],proof["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
