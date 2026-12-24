"""TRAMLINE. Frozen currents, fixed-deck full batch and exact restart.
Usage: python -I -B tramline_train.py HOME 1 decay pilot|pre|fit
"""
import sys,time,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_engine as e
from tramline_engine import w,torch,c,t,Cooling

CAP=200
END=c.c.TOTAL


def spec(job):
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("tramline_cases","tramline_engine","tramline_train","grover_cases","worldschool_balance",
           "worldschool_train","quickstep","bluelift_run","blueleaf_quick")}
    return dict(seed=job.seed,arm=job.arm,parent=w.PARENTS[job.seed-1],fixed=job.rest,programs=code,
                model=w.stamp(w.code()),deck=c.DECK,cases=[e.sha(g.x)for g in job.questions],
                input=e.sha(job.practice.x),target=e.sha(job.gold),alphabet=c.c.seal(job.letters),
                version=str(torch.__version__),last=e.CELLS,size=w.AMOUNT,state=28197,
                batch=300,labels=600,decay=0 if job.arm=="plain"else 2,rate=e.RATE,
                ticks=11,final=END,clip=1,betas=[.9,.999],rng=1)


def proof(job):
    return t.proof(job.part,job.opt,())


def capture(d,config,job,rows,tape,elapsed):
    j=rows[-1]["step"]
    assert j in c.SAVES
    body=dict(at=j,model=job.part.state_dict(),optimizer=job.opt.state_dict(),
              method=config,curve=rows,tape=tape,
              cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    record=d/f"step{j}.pt"
    r=dict(step=j,config=w.stamp(config),state=proof(job),trained=w.flat(job.part),
           curve=w.stamp(rows),tape=w.stamp(tape),spent=elapsed)
    if record.exists():
        # Power may have failed after a complete file but before its receipt.
        old=torch.load(record,map_location="cpu",weights_only=True)
        assert old.keys()==body.keys()
        def equal(x,y):
            if isinstance(x,dict):
                return x.keys()==y.keys()and all(equal(x[k],y[k])for k in x)
            if torch.is_tensor(x):
                return torch.equal(x,y.cpu())
            return x==y
        assert equal(old,body)
        r["file"]=w.digest(record)
    else:
        r["file"]=t.safe(record,lambda f:torch.save(body,f))
    t.note(d/f"step{j}.json",r)


def restore(d,config,job,j):
    ticket=w.read(d/f"step{j}.json")
    assert ticket["config"]==w.stamp(config)and ticket["step"]==j
    record=d/f"step{j}.pt"
    assert w.digest(record)==ticket["file"]
    body=torch.load(record,map_location="cpu",weights_only=True)
    assert body["at"]==j and body["method"]==config
    job.part.load_state_dict(body["model"],strict=True)
    assert w.flat(job.part)==ticket["trained"]
    job.opt.load_state_dict(body["optimizer"])
    torch.set_rng_state(body["cpu"])
    torch.cuda.set_rng_state(body["cuda"])
    assert proof(job)==ticket["state"]
    rows,tape=body["curve"],body["tape"]
    assert w.stamp(rows)==ticket["curve"]and w.stamp(tape)==ticket["tape"]
    assert [x["step"]for x in rows]==list(range(0,j+1,c.SAMPLES))
    assert all(rows[-1][k]==v for k,v in job.measure(j,True).items())
    return rows,tape,ticket["spent"]


def pilot(home,job,start,cool):
    verify=job.verify()
    initial=job.measure(0,True)
    torch.cuda.synchronize()
    a=time.monotonic()
    for j in range(1,CAP+1):
        job.graph.step(job.opt)
        if j%c.SAMPLES==0:last=job.measure(j)
        if j%200==0:cool.sample(home)
    torch.cuda.synchronize()
    b=time.monotonic()
    assert w.flat(job.net,job.part)==job.rest
    peak=torch.cuda.max_memory_allocated()
    projected=(a-start+(b-a)*END/CAP)*1.25+120.
    allow=int(projected<=e.SECONDS and peak<=e.LIMIT)
    return dict(permit=allow,peak=peak,projected=projected,steps=CAP,seconds=b-a,
                setup=a-start,elapsed=time.monotonic()-start,verification=verify,
                zero=initial,final=last,top=cool.top)


def run(home,seed,arm,mode):
    assert mode in ("pilot","pre","fit")and seed in (1,2,3)
    start=time.monotonic()
    cool=Cooling()
    cool.sample(home)
    torch.cuda.reset_peak_memory_stats()
    job=e.Course(home,seed,arm)
    config=spec(job)
    loc=c.directory(home,seed,arm)
    loc.mkdir(parents=True,exist_ok=True)
    dest=loc/(mode+".json")
    if dest.is_file():
        done=w.read(dest)
        assert done["config"]==config
        if mode=="pilot":assert done["permit"]
        print("TRAMLINE",seed,arm,mode,"already",w.digest(dest))
        return
    if mode=="pilot":
        trial=pilot(home,job,start,cool)
        t.note(dest,dict(config=config,**trial))
        print("pilot",seed,arm,trial["permit"],trial["verification"]["prefix_gap"],
              round(trial["seconds"],2),int(trial["projected"]),trial["peak"],flush=True)
        assert trial["permit"]
        return
    trial=w.read(loc/"pilot.json")
    assert trial["config"]==config and trial["permit"]and trial["steps"]==CAP
    assert job.verify()==trial["verification"]
    rows,tape,credit=[],[],0.
    stage=110 if mode=="pre"else END
    prior=None
    if mode=="fit":
        prior=w.read(loc/"pre.json")
        assert prior["config"]==config and len(prior["tape"])==10
    for j in reversed(c.SAVES):
        if j<=stage and (loc/f"step{j}.json").exists():
            rows,tape,credit=restore(loc,config,job,j)
            break
    if prior:
        assert rows and rows[:5]==prior["curve"]and tape==prior["tape"][:len(tape)]
    if not rows:
        assert not prior
        zero=job.measure(0,True)
        assert zero==trial["zero"]
        rows=[dict(**zero,floor=300,peak=0.,risk=0.)]
    offset=rows[-1]["step"]
    if prior and offset==100:credit=prior["elapsed"]
    peak,risk,floor=0.,0.,300
    clock=lambda:credit+time.monotonic()-start
    print("TRAMLINE",seed,arm,mode,offset,flush=True)
    for j in range(offset+1,stage+1):
        if j%200==1:
            cool.sample(home)
            assert clock()<e.SECONDS and torch.cuda.max_memory_allocated()<=e.LIMIT
        loss,size,hits=job.graph.step(job.opt)
        peak=max(peak,size)
        floor=min(floor,hits)
        risk+=loss
        if 100<j<=110:
            tape.append(dict(step=j,loss=loss,norm=size,hits=hits,signature=proof(job)))
            if prior:assert tape[-1]==prior["tape"][j-101]
        if j%c.SAMPLES==0:
            observation=job.measure(j,j in c.SAVES)
            if j==CAP:assert observation==trial["final"]
            rows.append(dict(**observation,peak=peak,floor=floor,risk=risk/c.SAMPLES))
            peak,risk,floor=0.,0.,300
        if j in c.SAVES:
            cool.sample(home)
            capture(loc,config,job,rows,tape,clock())
        if j in (100,110,200)or j%1000==0:
            print("TRAMLINE",seed,arm,mode,j,rows[-1]["practice"],rows[-1]["monitor"],round(clock(),2),flush=True)
    if prior:
        assert rows[:5]==prior["curve"] and tape==prior["tape"] and len(rows)==1281
    assert w.flat(job.net,job.part)==job.rest
    cool.sample(home)
    done=dict(config=config,elapsed=clock(),process=time.monotonic()-start,offset=offset,end=stage,
              pilot=w.digest(loc/"pilot.json"),top=cool.top,pause=cool.pause,cools=cool.count,
              last=w.flat(job.part),whole=w.flat(job.net),peak=torch.cuda.max_memory_allocated(),
              curve=rows,tape=tape)
    assert len(tape)==10 and done["elapsed"]<=e.SECONDS and done["peak"]<=e.LIMIT
    print("done",mode,seed,arm,t.note(dest,done),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
