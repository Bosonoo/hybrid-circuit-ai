"""WORKLIGHT. One unassisted response, a later question and a deterministic replay."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worklight_cases import deck,pin,ROOT,ARMS,BRANCH,audit
from counterpoint_run import (source,fit,torch,LIMIT,read,sha,save,fingerprint,validate)
import counterpoint_run as previous
DECK="cd7eaa5da534c28045ecc17bbc3cfa095a269f6fcbab5c8996de5f47a5b614db"


def code():
    return {**previous.code(),**{n:sha(Path(__file__).with_name(n+".py"))
                 for n in ("worklight_cases","worklight_run")}}


def place(h,i):
    p=h/ROOT/str(i)
    assert i in (1,2,3)and h==h.resolve()and p==p.resolve()
    assert not any((q/".git").exists()for q in p.parents)
    return p


def block(author,k):
    rows=deck()[12*k:12*(k+1)]
    start=author.clock.ticks
    first,state=author.say([r[6]for r in rows],limit=LIMIT)
    for v in state:assert torch.equal(v,v[:1].expand_as(v))
    initial=fingerprint(state)
    out,carry=author.say([r[7]for r in rows],state,limit=LIMIT)
    assert initial==fingerprint(state)
    saved=fingerprint(carry)
    follow,final=author.say([r[8]for r in rows],carry,limit=LIMIT)
    assert saved==fingerprint(carry)and initial==fingerprint(state)
    return dict(opening=first,initial=initial,reply=out,saved=saved,next=follow,
                done=fingerprint(final),ticks=author.clock.ticks-start)


@torch.no_grad()
def run(h,d,i,phase):
    assert phase in ("exam","repeat")and audit()==DECK
    reverse=phase=="repeat"
    p=place(h,i)
    p.mkdir(parents=True,exist_ok=True)
    path=p/(phase+".json")
    start=time.monotonic()
    expected=validate(h,i)
    if path.exists():
        x=read(path)
        assert pin(x["proof"])==x["stamp"]and x["proof"]["code"]==code()
        assert x["proof"]["model"]==expected
        if reverse:assert x["proof"]==read(p/"exam.json")["proof"]
        return
    temps=[]
    def check():
        assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(u.stat().st_size for u in p.parent.rglob("*")if u.is_file())<2**30
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        temps.append(fit.guard(h,start))
    check()
    t,model=source.act(h,d,i,"select")
    assert model==expected
    tick=t.clock.ticks
    data={}
    indices=range(16)
    for k in (reversed(indices)if reverse else indices):
        data[str(k)]=block(t,k)
        assert data[str(k)]["initial"]==data[str(4*(k//4)+(3 if reverse else 0))]["initial"]
        check()
    assert fingerprint(t.net.state_dict())==expected["model"]
    proof=dict(seed=i,model=model,deck=DECK,limit=LIMIT,steps=t.clock.ticks-tick,
               data=data,code=code(),engine=str(torch.__version__))
    if reverse:assert read(p/"exam.json")["proof"]==proof
    check()
    stamp=pin(proof)
    save(path,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start,
              peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("WORKLIGHT",i,phase,proof["steps"],stamp[:12],round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
