"""Causal timing, unsupported lead-ins, rollback and the old language stream."""
import argparse
from pathlib import Path
import sys
import time
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
import crossing as trial
import echoes
from fit_mature import parent_check
from folio_origin import lesson
from inflect import Inflect
import release
import salute
from trainer import now
from visit_full import fp


def groups(lead,seen):
    return tuple(trial.w.Line(name,seen,"",name.capitalize()+lead) for name in
             (("sorry","wait","correction") if seen else ("maybe","imagine if","i wonder if")))


SEEN=groups(", ",True)
FRESH=tuple(trial.w.Line(s,True,"",s.capitalize()+", ") for s in ("well","really","instead"))
NEG=groups(" ",False)


class NoBoundary:
    """Analysis of a single contact. Remove the second-newline inhibition."""
    def __init__(self,core):
        self.core=core

    def initial(self,n):
        return self.core.initial(n)

    def contact(self,key,current,valid):
        return salute.Reply.contact(self.core,key,current,valid)


def words(net):
    held=trial.w.w.held()
    rows=[]
    for control in ("trained","shift","off"):
        base=net.onset
        base.shift=int(control=="shift")
        backup=base.limits.clone()
        if control=="off":
            base.limits.zero_()
        for j in (0,1):
            for line in trial.LABELS+SEEN+FRESH+NEG:
                if control!="trained" and line.label!="actually":
                    continue
                result=trial.trace(net,trial.data(held,j,line))
                ok=result["exact"] if line.true else result["kept"]
                rows.append(dict(arm=control,form=j,label=line.label,positive=line.true,
                          fresh=line in FRESH+NEG,right=ok,**result))
        base.limits.copy_(backup)
        base.shift=0
    return rows


def visitors(net):
    dw=release.legacy().dw
    for deck,turns,origin in zip(("fresh","long"),(dw.PRACTICE_TURNS,dw.LONG_TURNS),echoes.ORIGINS,strict=True):
        start=time.perf_counter()
        ids,spans=dw.readers(origin,echoes.READERS,echoes.LENGTH,turns,spans=True)
        x=torch.from_numpy(ids).long()
        signals,counts=echoes.sequence(NoBoundary(net),x)
        records,examples=echoes.rows(dw,x,spans,signals)
        stats=echoes.summary(records)
        gates=echoes.score(counts.tolist(),stats)
        yield deck,dict(deck=deck,seed=net.seed,origin=origin,
               text=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
               totals=counts.tolist(),groups=stats,examples=examples,gates=gates,
               seconds=time.perf_counter()-start)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    source=parent_check(a.checkpoint,"inflect.json")
    lesson(source,parent_check)
    net,d=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is Inflect and d["config"]["stage"]=="rehearse_inflect"
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(seed=seed,stage=d["config"]["stage"],
          sha256=fp(a.checkpoint),checkpoint=a.checkpoint,sources=ck.source(),
          at=now(),exam=a.exam,updates=0,device="cpu",usd=0.,os_input=False))
    if a.exam=="words":
        before=time.perf_counter()
        rows=words(net.core)
        ck.record(out/"words.json",dict(seed=seed,seconds=time.perf_counter()-before,rows=rows))
        print(seed,[(r["arm"],r["label"],r["form"],r["right"]) for r in rows if r["right"]!=240 or r["label"]=="actually"])
    else:
        for deck,row in visitors(net.core):
            ck.record(out/(deck+".json"),row)
            print(seed,deck,row["groups"]["all"],row["gates"],flush=True)
    ck.record(out/"done.json",dict(seed=seed,exam=a.exam))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--exam",required=True,choices=("words","visitors"))
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
