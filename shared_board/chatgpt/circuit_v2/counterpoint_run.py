"""COUNTERPOINT. Four private alternative histories starting at one numerical state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpoint_cases import deck,pin,ARMS,ROOT,audit
from counterpoint_draw import draw,prefix,perturb,select,pick,torch
import intarsia_read as source
from intarsia_read import (fit,LIMIT,read,sha,save,fingerprint)
from loom_counts import rows

DECK="ac37b26a9f93aa1a0472e74ba7f166629190051af202068892d60eeff010ec44"


def code():
    return {**source.scripts(),**{n:sha(Path(__file__).with_name(n+".py"))
                 for n in ("counterpoint_cases","counterpoint_draw","counterpoint_run","bookcloth_say")}}


def place(h,i,a):
    p=h/ROOT/str(i)/a
    assert a in ARMS and i in (1,2,3)and h==h.resolve()and p==p.resolve()
    assert not any((q/".git").exists()for q in p.parents)
    return p


def validate(h,i):
    w,=[r for r in rows("writers","intarsia")if r["seed"]==i and r["arm"]=="select"]
    v,=[r for r in rows("runs","vignette")if r["seed"]==i and r["arm"]=="select"]
    d=source.path(h,i,"select")
    a,b=(read(d/(p+".json"))for p in ("exam","repeat"))
    assert a["proof"]==b["proof"]and pin(a["proof"])==w["exam"]==a["stamp"]==b["stamp"]==v["prior"]
    assert sha(d/"repeat.json")==w["repeat"]
    assert a["proof"]["scripts"]==source.scripts()
    assert v["model"]==w["model"]and v["n"]==w["n"]
    return a["proof"]["model"]


def block(author,i,k,arm,check):
    cards=deck()[k*12:k*12+12]
    ck=author.clock
    first,state=author.say([r[6]for r in cards],limit=LIMIT)
    for v in state:
        assert torch.equal(v,v[::6].repeat_interleave(6,0))
    initial=fingerprint(state)
    lines=[r[7]for r in cards]
    previous=None
    branches=[]
    results=[]
    ticks=ck.ticks
    minutes=time.monotonic()
    if arm=="greedy":
        regular,normal=author.say(lines,state,limit=LIMIT)
        ticks=ck.ticks
        minutes=time.monotonic()
    for n in range(4):
        noise=None if arm=="greedy"else perturb(i,k,n,LIMIT,ck.x.device)
        out,tail,info=draw(author,lines,state,LIMIT,arm,noise,previous)
        assert initial==fingerprint(state)
        if arm=="greedy":
            assert out==regular and fingerprint(tail)==fingerprint(normal)
        if arm=="depart"and n==0:previous=prefix(out,ck.x.device)
        results.append(dict(output=out,detail=info,state=fingerprint(tail)))
        branches.append(tail)
        check()
    draw_ticks=ck.ticks-ticks
    seconds=time.monotonic()-minutes
    which=select(results)
    carry=pick(branches,which)
    saved=fingerprint(carry)
    follow,final=author.say([r[9]for r in cards],carry,limit=LIMIT)
    assert saved==fingerprint(carry)and initial==fingerprint(state)
    assert all(r["state"]==fingerprint(s)for r,s in zip(results,branches,strict=True))
    return dict(opening=first,initial=initial,proposals=results,chosen=which,saved=saved,next=follow,
                  done=fingerprint(final),draw_ticks=draw_ticks),seconds


@torch.no_grad()
def run(h,d,i,phase):
    assert phase in ("exam","repeat")and pin(deck())==DECK
    reverse=phase=="repeat"
    start=time.monotonic()
    expected=validate(h,i)
    t,model=source.act(h,d,i,"select")
    assert model==expected
    prepare=time.monotonic()-start
    for a in (ARMS[::-1]if reverse else ARMS):
        p=place(h,i,a)
        p.mkdir(parents=True,exist_ok=True)
        path=p/(phase+".json")
        if path.exists():
            x=read(path)
            assert pin(x["proof"])==x["stamp"]and x["proof"]["code"]==code()
            if reverse:assert x["proof"]==read(p/"exam.json")["proof"]
            continue
        temps=[]
        origin=time.monotonic()
        tick=t.clock.ticks
        def check():
            assert time.monotonic()-origin+prepare<3600
            assert sum(u.stat().st_size for u in p.parent.rglob("*")if u.is_file())<2**30
            assert torch.cuda.max_memory_allocated()<6.5*2**30
            temps.append(fit.guard(h,origin))
        check()
        data={};duration=0.
        for k in ((1,0)if reverse else(0,1)):
            data[str(k)],elapsed=block(t,i,k,a,check)
            duration+=elapsed
        assert fingerprint(t.net.state_dict())==expected["model"]
        proof=dict(seed=i,arm=a,model=model,deck=DECK,limit=LIMIT,steps=t.clock.ticks-tick,
                     data=data,code=code(),engine=str(torch.__version__))
        if reverse:assert read(p/"exam.json")["proof"]==proof
        check()
        stamp=pin(proof)
        save(path,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-origin,draw=duration,
                    setup=prepare,peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
        print("COUNTERPOINT",i,a,phase,proof["steps"],stamp[:12],round(duration,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
