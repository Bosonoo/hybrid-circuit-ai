"""SPAREKEYLIVE. Carry the split-request teaching to a single free-running author."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_live as original
import sparekeyr_run as reader
from ballotboxr_live import (torch,fit,prompts,control,deck,pin,validate,DECK,LIMIT,read,sha,save,
    fingerprint,ALL,rows,parity,challenge,parent,train)
from workorder_cell import Talk as Writer

RESULT="v2sparekeylive28"
RULE="last_apart"


class Talk(Writer):
    def signals(self,net,layer,bank,features,past):
        return reader.local.step(net.floor,layer,net.switchplate,bank,features,past,"conflict")[0]


def code():
    return dict(previous=pin(original.code()),command=pin(reader.code()),live=sha(Path(__file__)))


def confirm(h,i,a):
    p=original.place(h,i,a)
    x,y=(read(p/f"{q}.json")for q in ("exam","repeat"))
    v,=[r for r in rows("runs","ballotboxrlive")if r["seed"]==i and r["arm"]==a]
    assert sha(p/"repeat.json")==v["repeat"]and v["exam"]==x["stamp"]==y["stamp"]==pin(x["proof"])
    assert x["proof"]==y["proof"]and x["proof"]["code"]==original.code()
    return x["proof"]


def prepare(h,out,i,a,ref,reverse,watch):
    t,meta=parent.author(h,out,i,a)
    assert meta["model"]==ref["model"]["original"]and meta["n"]==52730115
    vote,f=train.load(h,i,"guide","cuda")
    assert f["cfg"]["source"]["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["threader"]=train.Receiver(t.net.threader,vote)
    assert ref["model"]["model"]==fingerprint(t.net.state_dict())
    parity(t,ref)
    before=ref["scope"][1]
    watch()
    gate,trace=reader.learn.load(h,i,RULE,"cuda")
    rec,=[v for v in rows("runs","sparekeyr")if v["seed"]==i and v["arm"]==RULE]
    assert rec["start"]==fingerprint(t.net.switchplate.state_dict())
    assert rec["file"]==trace["mark"]["file"]and rec["model"]==fingerprint(gate.state_dict())
    assert sha(reader.place(h,i,RULE)/"repeat.json")==rec["repeat"]
    t.net["switchplate"]=gate
    t=Talk(t,"both")
    n=sum(p.numel()for p in t.net.parameters())
    assert n==ref["model"]["n"]and not any(p.requires_grad for p in t.net.parameters())
    after=challenge(t,reverse,watch)
    return t,dict(n=n,original=ref["model"]["model"],model=fingerprint(t.net.state_dict()),
                   reader=rec["model"],control=pin(ref)),(before,after)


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
    print("SPAREKEYLIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
