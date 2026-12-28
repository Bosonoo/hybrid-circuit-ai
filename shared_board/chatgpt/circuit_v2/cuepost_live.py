"""CUEPOSTLIVE. Same unfrozen positions as CUEPOST, frozen on every history."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepost_fit as command
import pitchpipe_run as cut
from pitchpipe_run import (torch,fit,prompts,parent,speech,deck,pin,validate,DECK,LIMIT,
                           read,sha,save,fingerprint,rows,parity,live,confirm,ALL)

RESULT="v2cuepostlive28"


def code():
    return dict(parent=pin(cut.code()),command=pin(command.code()),reader=sha(Path(__file__)))


def prepare(home,out,i,a,ref):
    t,m=live.prepare(home,out,i,a,live.reference(home,i,a))
    assert m==ref["model"]
    parity(t,ref)
    gate=t.net.threader
    version=command.apply(home,i,"anchor",gate)
    r,=[v for v in rows("runs","cuepost")if v["seed"]==i and v["arm"]=="anchor"]
    assert r["final"]==version["mark"]["file"]and r["model"]==fingerprint(gate.state_dict())
    stamp=fingerprint(t.net.state_dict())
    assert stamp!=m["model"]and sum(p.numel()for p in t.net.parameters())==m["n"]
    return t,dict(n=m["n"],model=stamp,control=pin(ref),original=m["model"],command=r["model"])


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
    print("CUEPOSTLIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
