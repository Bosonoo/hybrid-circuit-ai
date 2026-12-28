"""SERIF. Direct, paired writer visits. All inputs and reference episodes fixed."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_run as first
import recoat_run as second
import jacket_run as original
from playhouse_read import (DEPTH,fit,pin,record,LIMIT,PURPOSE,tr,save,read,sha,rows,fingerprint)
from serif_cell import torch,Shift,ARMS,N,EXTRA
from serif_say import Talk
from midword_run import source,examine
DECKS=("frontporch","recoat")


def scripts():
    return {**first.scripts(),**second.scripts(),**{f:sha(Path(__file__).with_name(f+".py"))
            for f in ("serif_run","serif_say","serif_cell","midword_run","midword_cell")}}


def folder(home,i,a):
    assert i in (1,2,3)and a in ARMS
    d=home/"v2serif28"/(a+str(i))
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def adjustment(net,ref,old,new,a):
    delta=Shift(old["relay"],new["relay"],a)
    assert delta.enter.energy>0 and delta.leave.energy>0
    net["adjustment"]=delta.to(next(net.parameters()).device)
    assert sum(q.numel()for q in net.parameters())==N+EXTRA[a]and not any(q.requires_grad for q in net.parameters())
    meta=dict(start=ref["new"],lesson=ref["lesson"],before=ref["before"]["relay"],after=ref["after"]["relay"],
        params=N+EXTRA[a],additional=EXTRA[a],energy1=delta.enter.energy,energy2=delta.leave.energy)
    return meta


@torch.no_grad()
def run(home,out,i,phase):
    assert phase in ("exam","repeat")
    reverse=phase=="repeat"
    start=time.monotonic()
    ref=source(i)
    fit.old.status(home,start)
    net,lex,s,part,old,new,desc=original.recover(home,out,i)
    setup=round(1000*(time.monotonic()-start))
    for a in ARMS[::-1]if reverse else ARMS:
        d=folder(home,i,a)
        d.mkdir(parents=True,exist_ok=True)
        f=d/(phase+".json")
        assert fingerprint(net.state_dict())==desc["new"]
        if f.exists():
            prev=read(f)
            q=prev["proof"]
            assert pin(q)==prev["stamp"]and q["prior"]==ref and q["scripts"]==scripts()
            if reverse:assert q==read(d/"exam.json")["proof"]
            continue
        began=time.monotonic()
        temps=[]
        def watch():
            temps.append(fit.old.status(home,began))
            assert time.monotonic()-start<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
            assert shutil.disk_usage(home).free>17*2**30
        watch()
        meta=adjustment(net,desc,old,new,a)
        stamp=fingerprint(net.state_dict())
        policy=Talk(net,lex,s,fit.PORT,DEPTH["linked"])
        before=policy.clock.ticks
        scores={}
        for dataset in (DECKS[::-1]if reverse else DECKS):
            scores[dataset]=examine(policy,reverse,watch,first if dataset=="frontporch"else second)
        prior,goals=record(policy,i,reverse,watch)
        watch()
        assert stamp==fingerprint(net.state_dict())
        proof=dict(seed=i,arm=a,script=pin(scripts()),scripts=scripts(),prior=ref,method=meta,
                model=stamp,limit=LIMIT,ticks=policy.clock.ticks-before,logs=scores,records=prior,goals=goals,
                purpose=PURPOSE[i-1],deck=tr.PIN)
        digest=pin(proof)
        if reverse:assert proof==read(d/"exam.json")["proof"]
        save(f,dict(proof=proof,stamp=digest,peak=torch.cuda.max_memory_allocated(),warm=max(temps),
                    setup_ms=setup,seconds=time.monotonic()-began))
        del policy
        del net["adjustment"]
        assert fingerprint(net.state_dict())==desc["new"]
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<1536*2**20
        print("SERIF",i,a,phase,proof["ticks"],digest[:12],round(time.monotonic()-began,1),flush=True)
        watch()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for v in (sys.argv[4:][::-1]if sys.argv[3]=="repeat"else sys.argv[4:]):
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
