"""BROADLOOM. Serial visits, conditional answer twins and earlier visits."""
from pathlib import Path
import sys,time,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom as train
from broadloom import replay,wire,w,base,read,save,case,sha,torch,load,place,LESSONS,root


def source():
    return dict(**train.source(),broadloom_read=sha(Path(__file__)))


def histories(c,out,i,reverse,watch):
    d=place(out,i)
    worlds=w.paired(i)
    assert case.old.digest(worlds)==train.PINS[i-1]
    data={}
    for j in replay.order(range(8),reverse):
        watch()
        block=worlds[12*j:12*j+12]
        lines,goals,other,query=zip(*block)
        start,state=c.say([x[0]for x in lines])
        before=replay.signature(state)
        if j==0:
            path=d/"history_ongoing.pt"
            state,tag=replay.save_or_check(path,state,reverse)
            assert before==tag
            saved=dict(tag=tag,pin=sha(path),bytes=path.stat().st_size)
        intro,missing=c.say(other)
        second=replay.signature(missing)
        twins=dict(present=state,absent=missing,
                   to_absent=(missing[0],state[1]),to_present=(state[0],missing[1]),
                   sham=(state[0],state[1].clone()))
        checks={}
        for key in replay.order(tuple(twins),reverse):
            checks[key]=c.say(query,twins[key])[0]
        assert checks["present"]==checks["sham"]
        assert replay.signature(state)==before and replay.signature(missing)==second
        events=[start]
        for k in range(1,6):
            event,state=c.say([x[k]for x in lines],state)
            events.append(event)
        data[str(j)]=dict(events=events,replacement=intro,branches=checks,memory=before,
                          missing=second,after=replay.signature(state))
    return dict(rows=data,saved=saved)


def examine(c,src,out,i,phase):
    # Same clock, conversation, interventions and reverse-order replay as LOOM.
    variant="normal"
    reverse=phase=="repeat"
    start=time.monotonic()
    heat=[]
    def watch():
        heat.append(replay.status(out,start))
    watch()
    d=place(out,i)
    model,receipt=load(out,c.surface,i)
    c.modules["joint"]=model
    c.refs["joint"]=receipt
    path=d/f"{variant}_{phase}.json"
    pin=dict(seed=i,variant=variant,device_engine=str(torch.__version__),code=source(),tests=base.PINS[i-1],
             parent=wire.PARENTS[i-1],current=receipt,clock=c.clock.proof,mask=replay.freeze(c.legal),
             limit=replay.CAP)
    assert case.old.digest({k:case.heldout(i,k)for k in case.TAGGED})==pin["tests"]
    if path.exists():
        assert read(path)["proof"]["pin"]==pin
        return
    clock=c.clock.ticks
    daily=replay.old_visits(c,src,i,variant,reverse,watch)
    trial=replay.stories(c,out,i,variant,reverse,watch)
    carried=histories(c,out,i,reverse,watch)
    proof=dict(pin=pin,ordinary=daily,serial=carried,**trial,ticks=c.clock.ticks-clock)
    if reverse:assert proof==read(d/"normal_exam.json")["proof"]
    c.assert_integrity()
    watch()
    save(path,dict(proof=proof,temperature=max(heat),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-start))
    print("BROADLOOM",out.name,i,phase,wire.stamp(proof)[:16],proof["ticks"],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    assert phase in ("exam","repeat") and out.is_dir()and src.is_dir()and os.environ["CIRCUIT_V2_HOME"]==str(out)
    guests={}
    for token in sys.argv[4:]:
        v,course=token.split("/")
        i=int(v)
        assert i in (1,2,3) and course in LESSONS
        loc=root(out,course)
        if i not in guests:
            guests.clear()
            replay.status(loc,time.monotonic())
            guests[i]=replay.Companion(src,out,i,())
        with torch.no_grad():examine(guests[i],src,loc,i,phase)
