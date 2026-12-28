"""PITCHPIPE. Remove the one-shot THREADER bias across all owner contacts, with its addressing intact."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_live as live
from switchplate_live import (torch,fit,prompts,parent,speech,deck,pin,validate,DECK,LIMIT,
                               read,sha,save,fingerprint,rows)

ALL=("vary",)
RESULT="v2pitchpipe28"


def code():
    return dict(switchplatelive=pin(live.code()),reader=sha(Path(__file__)))


class Cut(speech.Talk):
    def signals(self,*args):
        memory,contact,details,state,bias,command,borrow,measure=super().signals(*args)
        assert bias.isfinite().all() and bias.shape==(len(memory),17)
        return memory,contact,details,state,bias*0.,command,borrow,measure


def confirm(home,i,a):
    p=live.place(home,i,a)
    base,repeat=(read(p/(s+".json"))for s in ("exam","repeat"))
    v,=[r for r in rows("runs","switchplatelive")if r["seed"]==i and r["arm"]==a]
    assert sha(p/"repeat.json")==v["repeat"]and v["exam"]==base["stamp"]==repeat["stamp"]==pin(base["proof"])
    assert base["proof"]==repeat["proof"]and base["proof"]["code"]==live.code()
    return base["proof"]


def parity(t,proof):
    rows=deck()[:12]
    ref=proof["data"]["0"]
    opening,before=t.say([z[5]for z in rows])
    assert opening==ref["opening"]and fingerprint(before)==ref["before"]
    for panel in ("act","ask"):
        trial=ref["cases"][panel]
        output,after=t.say([z[-1][panel][0]for z in rows],before)
        assert output==trial["output"]and fingerprint(after)==trial["saved"]


def prepare(home,out,i,a,ref):
    t,m=live.prepare(home,out,i,a,live.reference(home,i,a))
    assert m==ref["model"]
    parity(t,ref)
    return Cut(t,"both"),dict(n=m["n"],model=m["model"],control=pin(ref),original=m["model"])


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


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
    ref=confirm(home,i,a)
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
    print("PITCHPIPE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
