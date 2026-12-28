"""PHRASING. Frozen interventions on the visible wording only."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phrasing_cases as q
import plotpoint_read as pr
from plotpoint_read import torch,deck,fit,read,sha,pin,save,fingerprint,DECK,LIMIT,rows

ROOT="v2phrasing28"
SCHEDULE="af7755d58558baf8c7e8ed2c1a82380b35b05da54f0d792b448b304999ce8aac"
REFERENCE={"0000go":"act","1111go":"reword"}


def code():
    return dict(prior=pin(pr.code()),deck=sha(Path(q.__file__)),run=sha(Path(__file__)))


def place(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d.resolve()==d and h.is_dir()
    assert not any((u/".git").exists()for u in (d,*d.parents))
    return d


def base(h,i):
    d=pr.place(h,i,"branch")
    data,replay=(read(d/(k+".json"))for k in ("exam","repeat"))
    prev,=[r for r in rows("runs","plotpoint")if (r["seed"],r["arm"])==(i,"branch")]
    v=data["proof"]
    assert v==replay["proof"]and pin(v)==data["stamp"]==replay["stamp"]==prev["exam"]
    assert sha(d/"repeat.json")==prev["repeat"]
    assert v["seed"]==i and v["deck"]==DECK and v["code"]==pr.code()
    assert v["model"]["model"]==prev["model"]and v["model"]["n"]==52733417
    return v


def simulate(t,ref,rev,watch):
    def order(x):return x[::-1]if rev else x
    def say(lines,prev=None):return t.say(lines,prev,limit=LIMIT,variant="both")
    data={}
    for k in order(tuple(range(4,8))):
        current=deck()[k*12:k*12+12]
        original=ref["data"][str(k)]
        watch()
        opening,anchor=say([u[5]for u in current])
        before=fingerprint(anchor)
        assert opening==original["opening"]and before==original["before"]
        for x in anchor:assert torch.equal(x,x[::4].repeat_interleave(4,0))
        trials={}
        for arm in order(q.ARMS):
            prompts=[q.build(u,arm)for u in current]
            answer,state=say(prompts,anchor)
            saved=fingerprint(state)
            if k==4 and arm in ("0001go","1111stop"):
                again,check=say(list(prompts),tuple(x.clone() for x in anchor))
                assert answer==again and saved==fingerprint(check)
            later,ending=say([u[7]for u in current],state)
            assert before==fingerprint(anchor)and saved==fingerprint(state)
            trials[arm]=dict(prefix=[],output=answer,next=later,initial=before,saved=saved,done=fingerprint(ending))
            if arm in REFERENCE:assert original["cases"][REFERENCE[arm]]==trials[arm]
            if len(trials)%4==0:watch()
        data[str(k)]=dict(opening=opening,before=before,cases=trials)
        print("PHRASING",t.clock.ticks,k,len(trials),flush=True)
    return data


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and q.test()==SCHEDULE and pr.validate()==DECK
    start=time.monotonic()
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    f=d/(phase+".json")
    assert f.resolve()==f
    ref=base(h,i)
    rev=phase=="repeat"
    if f.exists():
        z=read(f)
        assert z["stamp"]==pin(z["proof"])and z["proof"]["code"]==code()and z["proof"]["prior"]==pin(ref)
        if rev:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    samples=[]
    def watch():
        assert sum(v.stat().st_size for v in d.parent.rglob("*")if v.is_file())<2**30
        samples.append(fit.guard(h,start))
    watch()
    control=pr.confirm(h,i,"branch")
    t,model,scope=pr.prepare(h,out,i,"branch",control,rev,watch)
    assert model==ref["model"]and list(scope)==ref["scope"]
    beginning=t.clock.ticks
    visits=simulate(t,ref,rev,watch)
    assert model["model"]==fingerprint(t.net.state_dict())
    proof=dict(seed=i,model=model,deck=SCHEDULE,prior=pin(ref),data=visits,
               steps=t.clock.ticks-beginning,code=code(),engine=str(torch.__version__))
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    mark=pin(proof)
    save(f,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(samples)))
    print("PHRASING",i,phase,mark[:16],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
