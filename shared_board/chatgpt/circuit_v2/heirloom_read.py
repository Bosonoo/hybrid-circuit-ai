"""HEIRLOOM. No teacher, one matched checkpoint across all reply panels."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import heirloom_train as fit
import frontporch_run as first
import recoat_run as second
from heirloom_train import torch,guard,save,read,fingerprint,ARMS,rows,sha
from playhouse_read import voice,DEPTH,pin,record,LIMIT,PURPOSE,tr
DECKS=("frontporch","recoat")


def scripts():
    return {**fit.code(),**first.scripts(),**second.scripts(),"heirloom_read":sha(Path(__file__))}


def folder(home,i,a):return fit.place(home,i,a)/"writer"


def source(i):
    a,=[r for r in rows("runs","recoat")if r["seed"]==i and r["arm"]=="w111"]
    b,=[r for r in rows("runs","frontporch")if r["seed"]==i and r["arm"]=="linked"]
    assert a["model"]==b["model"]and (a["deck"],b["deck"])==(second.PIN,first.PIN)
    return pin([b,a])


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    began=time.monotonic()
    d=folder(home,i,a)
    d.mkdir(exist_ok=True)
    dest=d/(phase+".json")
    reverse=phase=="repeat"
    ref=source(i)
    if dest.exists():
        x=read(dest)
        assert pin(x["proof"])==x["stamp"]and x["proof"]["scripts"]==scripts()and x["proof"]["prior"]==ref
        if reverse:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        temps.append(guard(home,began))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    net,lex,s,learned=fit.ready(home,out,i,a)
    assert sum(w.numel()for w in net.parameters())==fit.TOTAL and not any(w.requires_grad for w in net.parameters())
    stamp=fingerprint(net.state_dict())
    policy=voice.Talk(net,lex,s,fit.PORT,DEPTH["linked"])
    before=policy.clock.ticks
    scores={}
    for dataset in (DECKS[::-1]if reverse else DECKS):
        scores[dataset]=(first if dataset=="frontporch"else second).examine(policy,reverse,watch)
        watch()
    prior,goals=record(policy,i,reverse,watch)
    watch()
    assert stamp==fingerprint(net.state_dict())
    proof=dict(seed=i,arm=a,script=pin(scripts()),scripts=scripts(),prior=ref,learned=learned,
           model=stamp,limit=LIMIT,ticks=policy.clock.ticks-before,logs=scores,records=prior,goals=goals,
           purpose=PURPOSE[i-1],deck=tr.PIN)
    digest=pin(proof)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    save(dest,dict(proof=proof,stamp=digest,peak=torch.cuda.max_memory_allocated(),
                   warm=max(temps),seconds=time.monotonic()-began))
    watch()
    print("HEIRLOOM",i,a,phase,proof["ticks"],digest[:12],round(time.monotonic()-began,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for arg in (sys.argv[4:][::-1]if sys.argv[3]=="repeat"else sys.argv[4:]):
        i,a=arg.split("/")
        run(home,out,int(i),a,sys.argv[3])
