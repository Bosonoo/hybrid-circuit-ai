"""BALLOTBOXRLIVE. Reapply the original WORKORDER Need writer to changing instructions."""
from pathlib import Path
import sys,time,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_read as parent
import ballotboxr_run as routing
from ballotboxr_run import train,c
from workorder_read import (torch,fit,prompts,control,deck,pin,validate,DECK,LIMIT,
                             read,sha,save,fingerprint)
from loom_counts import rows
from pitchpipe_run import parity

ALL=("need",)
RESULT="v2ballotboxrlive28"
import ballotbox_live as common
from ballotbox_live import IDS,BRANCH,prompt,challenge,confirm


def code():
    return dict(previous=pin(common.code()),command=pin(routing.code()),live=sha(Path(__file__)))


def prepare(h,out,i,a,ref,reverse,watch):
    t,meta=parent.author(h,out,i,a)
    assert meta==ref["model"]and meta["n"]==52730115
    parity(t,ref)
    core=t.net.threader
    initial=challenge(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==meta["model"]
    neutral=train.Vote("guide").to("cuda").eval().requires_grad_(False)
    t.net["threader"]=train.Receiver(core,neutral)
    parity(t,ref)
    vote,f=train.load(h,i,"guide","cuda")
    t.net["threader"]=train.Receiver(core,vote)
    assert f["cfg"]["source"]["threader"]==fingerprint(core.state_dict())
    r,=[v for v in rows("runs","ballotboxr")if v["seed"]==i and v["arm"]=="guide"]
    assert r["final"]==f["mark"]["file"]and r["model"]==fingerprint(t.net.threader.state_dict())
    n=sum(p.numel()for p in t.net.parameters())
    assert n==meta["n"]+train.NEW and not any(p.requires_grad for p in t.net.parameters())
    after=challenge(t,reverse,watch)
    return t,dict(n=n,original=meta["model"],model=fingerprint(t.net.state_dict()),command=r["model"],
                  control=pin(ref)),(initial,after)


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
    before=pin(ref)
    t,weights,extra=prepare(home,out,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("BALLOTBOXRLIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
