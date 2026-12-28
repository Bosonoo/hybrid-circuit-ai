"""WIDESPANR. Branch language contacts at the original accounts. Same voltages and body in each arm."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widespanr_fit as training
import wordfront_run as original
import widespan_run as test
from widespanr_fit import (place,guard,fit,torch,fingerprint,parts,read,save,sha,pin,ALL,ARMS,lessons)
from wordfront_run import contact,order,rows,reader,deck,FIRST
CHECKS=(*test.PANELS,)
TRIALS=tuple(original.reader.c.TRIALS)
VARIANTS=tuple((p,b)for p in original.PANELS for b in (0,1))


def code():
    return dict(train=pin(training.code()),prior=pin(test.code()),eval=sha(Path(__file__)))


def prior(h,i,task,tag):
    d=task.place(h,i)
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    r,=[u for u in rows("runs",tag)if u["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert task.code()==z["cfg"]["code"]and sha(d/"repeat.json")==r["repeat"]
    return r["exam"],z["batches"]


def episodes(stack,reverse,check):
    older=reader.regression(stack,reverse)
    testset={}
    for p in order(TRIALS,reverse):
        testset[p]=[reader.trace(stack,deck()[j:j+24],p)for j in order((48,72),reverse)]
        if reverse:testset[p].reverse()
        check()
    shared={}
    for j in order(range(FIRST,96,12),reverse):
        opening,state,_=contact(stack,[r[5]for r in deck()[j:j+12]])
        start=fingerprint(state)
        assert all(torch.equal(v,v[::4].repeat_interleave(4,0))for v in state)
        received={}
        for p in order(CHECKS,reverse):
            received[p]=test.measure(stack,j,p,state,"normal")
            assert start==fingerprint(state)
        goals={}
        for p,b in order(VARIANTS,reverse):
            goals[p,b]=original.observe(stack,j,p,b,state)
            assert start==fingerprint(state)
        shared[j]=dict(j=j,start=start,opening=fingerprint(opening),
                cases={p:received[p]for p in CHECKS},trials=[goals[key]for key in VARIANTS])
        check()
    return dict(earlier=older,tests={k:testset[k]for k in TRIALS},shared=[shared[j]for j in sorted(shared)])


def aligned(q,one,two):
    assert len(q["shared"])==len(one)==4 and len(two)==4*len(CHECKS)
    for k,(v,u)in enumerate(zip(q["shared"],one,strict=True)):
        assert v["start"]==u["start"]and v["opening"]==u["welcome"]and v["trials"]==u["tests"]
        for n,p in enumerate(CHECKS):assert v["cases"][p]==two[len(CHECKS)*k+n]["normal"]


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    reverse=phase=="repeat"
    d=place(h,i)
    path=d/(phase+".json")
    guard(h,start)
    orig,cfg=parts(h,out,i)
    previous,one=prior(h,i,original,"wordfront")
    other,two=prior(h,i,test,"widespan")
    proof=dict(seed=i,source=cfg,previous=previous,other=other,code=code())
    loaded={}
    for arm in ARMS:
        model,cert=training.load(h,i,arm,orig[-1])
        assert cert["cfg"]["base"]==cfg
        loaded[arm]=(model,cert["mark"]["file"])
    loaded["initial"]=(orig[-1],cfg["reader"])
    proof["links"]={a:v[1]for a,v in loaded.items()}
    if path.exists():
        data=read(path)
        assert data["stamp"]==pin(data["proof"])and data["proof"]["cfg"]==proof
        if reverse:assert read(d/"exam.json")["proof"]==data["proof"]
        return
    results={}
    for arm in order(ALL,reverse):
        model=loaded[arm][0]
        s=fingerprint(model.state_dict())
        block=episodes((*orig[:3],model),reverse,lambda:guard(h,start))
        if arm=="initial":aligned(block,one,two)
        assert fingerprint(model.state_dict())==s
        results[arm]=dict(model=s,**block)
        print("WIDESPANR",i,phase,arm,pin(block)[:12],round(time.monotonic()-start,2),flush=True)
    x=dict(cfg=proof,arms={a:results[a]for a in ALL})
    if reverse:assert read(d/"exam.json")["proof"]==x
    guard(h,start)
    save(path,dict(proof=x,stamp=pin(x),seconds=time.monotonic()-start))


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for value in sys.argv[4:]:run(h,out,int(value),sys.argv[3])
