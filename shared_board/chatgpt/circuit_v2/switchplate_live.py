"""SWITCHPLATELIVE. Present the learned intermediate evidence to both frozen writers."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_read as parent
from foundry_read import read,save,sha,torch,fingerprint,deck,DECK,pin,prompts,LIMIT,validate,fit
import switchplate_say as speech
import switchplate_run as review
from loom_counts import rows

ALL=("steady","vary")
RESULT="v2switchplatelive28"


def code():
    return dict(prior=pin(parent.code()),contact=pin(review.code()),
        live=sha(Path(__file__)),speaker=sha(Path(speech.__file__)))


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


def reference(h,i,a):
    p=parent.place(h,i,a)
    x,y=(read(p/(v+".json"))for v in ("exam","repeat"))
    first,=[r for r in rows("runs","foundry")if r["seed"]==i and r["arm"]==a]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])==first["exam"]
    assert sha(p/"repeat.json")==first["repeat"]and x["proof"]["code"]==parent.code()
    return x["proof"]


def prepare(h,out,i,a,ref):
    t,weights=parent.author(h,out,i,a)
    assert weights==ref["model"]
    w,info=review.fit.load(h,i,"guide","cuda")
    r,=[v for v in rows("runs","switchplate")if v["seed"]==i and v["course"]=="guide"]
    assert info["mark"]["file"]==r["checkpoint"]and fingerprint(w.state_dict())==r["endpoint"]
    src=info["cfg"]["source"]
    assert r["source"]==pin(src)
    assert src["floor"]==fingerprint(t.net.floor.state_dict()) and src["view"]==fingerprint(t.surface.body)
    assert src["spelling"]==fingerprint(t.surface.book)and src["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["switchplate"]=w
    n=sum(q.numel()for q in t.net.parameters())
    assert n==52730115 and not any(q.requires_grad for q in t.net.parameters())
    # Cut the new pathway and require unchanged state, route attempts and free pieces.
    base=speech.Talk(t,"base")
    examples=deck()[:12]
    prefix,initial=base.say([z[5]for z in examples])
    question,after=base.say([z[-1]["act"][0]for z in examples],initial)
    first=ref["data"]["0"]
    assert prefix==first["opening"]and fingerprint(initial)==first["before"]
    task=first["cases"]["act"]
    assert question==task["output"]and fingerprint(after)==task["saved"]
    return speech.Talk(t,"both"),dict(n=n,original=weights["model"],guide=r["endpoint"],
        source=pin(src),control=pin(ref),model=fingerprint(t.net.state_dict()))


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and validate()==DECK
    begin=time.monotonic()
    target=place(home,i,a)
    target.mkdir(exist_ok=True,parents=True)
    loc=target/(phase+".json")
    if loc.exists():
        d=read(loc)
        assert d["stamp"]==pin(d["proof"])and d["proof"]["code"]==code()
        if phase=="repeat":assert d["proof"]==read(target/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**30
        temps.append(fit.guard(home,begin))
    watch()
    ref=reference(home,i,a)
    t,weights=prepare(home,out,i,a,ref)
    tick=t.clock.ticks
    reverse=phase=="repeat"
    earlier=prompts.record(t,reverse,watch)
    data=parent.simulate(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("SWITCHPLATELIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
