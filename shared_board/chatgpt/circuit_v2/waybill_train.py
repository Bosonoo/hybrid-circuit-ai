"""WAYBILL. Two equal-cost education methods for the unchanged OPEN writer."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_quick as speed
from blueleaf_quick import p,w,t,q
from blueleaf_train import torch
import waybill_deck as d

RATE=.0003
FLOOR=.00003
TOTAL=1000
SAVES=(100,300,1000)


class Thermal:
    def __init__(self):
        self.top=self.count=0
        self.pause=0.
    sample=speed.Job.sample


def stamp(home,i,arm,plan,fixed):
    assert arm in d.c.MODES and p.MIX==.75
    scripts={k:w.digest(Path(__file__).with_name(k+".py"))for k in
        ("quickclass","quickstep","blueleaf_quick","blueleaf_train","seafold_trial",
         "worldschool_train","worldschool_clock","waybill_train")}
    return dict(seed=i,arm=arm,plan=w.stamp(plan),parent=w.PARENTS[i-1],fixed=fixed,
                core=w.stamp(w.code()),code=scripts,version=str(torch.__version__),amount=w.AMOUNT,
                active=w.CHANGE,values=28197,total=TOTAL,saved=list(SAVES),rate=RATE,final=FLOOR,
                schedule="50 cosine",clip=1.,optimizer="Adam",dtype="bf16",mix=p.MIX,
                width=12,span=256,timing=w.stamp(speed.qualified(home)))


def learn(home,i,arm,phase):
    assert phase in ("pre","fit")and arm in d.c.MODES
    begin=time.monotonic()
    therm=Thermal()
    therm.sample(home)
    target=d.root(home,i)/arm
    target.mkdir(exist_ok=True)
    plan,x,y=d.load(home,i,arm)
    model,part,fixed=t.base(home,i)
    config=stamp(home,i,arm,plan,fixed)
    stop=110 if phase=="pre"else TOTAL
    out=target/(phase+".json")
    if out.exists():
        old=w.read(out)
        assert old["spec"]==config and old["end"]==stop
        print("verified existing",i,arm,phase,flush=True)
        return
    p.fast.enable()
    model.train()
    opt=torch.optim.Adam(part.parameters(),lr=RATE,foreach=False)
    carry=model.initial(12)
    assert sum(v.numel()for g in carry for v in g)==28197*12
    rows=[]
    durations=[]
    for j in reversed(SAVES):
        if j<=stop and (target/f"step{j}.json").exists():
            carry,rows,durations=t.restore(target,j,config,part,opt)
            break
    offset=len(rows)
    trial=None
    if phase=="fit":
        trial=w.read(target/"pre.json")
        assert offset>=100 and trial["spec"]==config
        assert rows[:110]==trial["history"][:min(110,offset)]
    x,y=(torch.from_numpy(u).to(device="cuda",dtype=torch.long)for u in (x,y))
    torch.cuda.reset_peak_memory_stats()
    engine=q.Engine()
    heat=[]
    old=p.STEP,p.FLOOR
    try:
        p.STEP,p.FLOOR=RATE,FLOOR
        for j in range(offset+1,stop+1):
            if j%25==1:heat.append(therm.sample(home))
            t0=time.monotonic()
            record,carry=engine.tick(model,part,opt,carry,x[j-1],y[j-1],j,j-1,TOTAL,plan["sizes"][j-1])
            if j in SAVES:record["proof"]=p.proof(part,opt,carry)
            assert record["step"]==record["window"]==j and record["old_labels"]>0
            if trial and j<=110:assert record==trial["history"][j-1]
            torch.cuda.synchronize()
            durations.append(time.monotonic()-t0)
            rows.append(record)
            if j in SAVES:t.capture(target,j,config,part,opt,carry,rows,durations)
            if j in (1,110)or j%100==0:
                print("WAYBILL",i,arm,j,round(record["loss"],5),heat[-1],round(time.monotonic()-begin,1),flush=True)
    finally:
        p.STEP,p.FLOOR=old
    assert len(rows)==len(durations)==stop and w.flat(model,part)==fixed
    if trial:
        assert rows[:110]==trial["history"]and rows[-1]["rate"]==FLOOR
        assert sum(r["labels"]for r in rows)==plan["labels"]
        assert sum(r["old_labels"]for r in rows)==plan["rehearsal"]
    scores=dict(history=rows,spec=config,end=stop,offset=offset,combined=w.flat(model),last=w.flat(part),
               elapsed=time.monotonic()-begin,updates=engine.count,cold=engine.cold,durations=durations,
               peak=torch.cuda.max_memory_allocated(),temperatures=heat+[therm.sample(home)],maximum=therm.top,
               waits=therm.count,pause=therm.pause,restored=10 if trial else 0)
    print(t.note(out,scores),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for value in sys.argv[3:]:
        seed,arm=value.split("/")
        learn(Path(sys.argv[1]),int(seed),arm,sys.argv[2])
        import gc
        gc.collect()
        torch.cuda.empty_cache()
