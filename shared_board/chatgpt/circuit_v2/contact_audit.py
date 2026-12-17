"""Offline readout analysis. The word list and correct labels stay in this test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import assembly
from barrier import Barrier
import balance
import checkpoint as ck
from fit_barrier import project
from paper_window import Pad
from trainer import now
from weave import M,replay


def closed(txt):
    return re.findall("[a-z']+(?=[^a-z'])",txt.lower())


@torch.no_grad()
def diagnose(net,pad,rows,seed,key):
    assert isinstance(net,Barrier)
    practice=[(str(s),int(k)) for j in range(8)
              for s,k in zip(*balance.practice(seed,j),strict=True)]
    deny,ok=[Counter(w for line,v in practice if (v!=0)==k for w in set(closed(line))) for k in (0,1)]
    trials=[r[key] for r in rows]
    tokens=[closed(t) for t in trials]
    names=sorted(set(deny)|set(ok)|{w for t in tokens for w in t})
    encoded=F.pad(replay(net,pad,[w+"." for w in names])[:,:M],(0,M))
    logits=net.retina.inhibit(encoded).flatten().tolist()
    score=dict(zip(names,logits,strict=True))
    signal=project(net,pad,trials)
    decisions=net.retina.evidence(signal).argmax(1)
    # The maximum projected word may disagree if a read was truncated.
    discrepancies=0
    over=Counter()
    misses=[]
    for line,r,words,choice in zip(trials,rows,tokens,decisions.tolist(),strict=True):
        strongest=max(words,key=score.get,default=None)
        hit=strongest is not None and score[strongest]>=0.
        discrepancies+=int(hit!=(choice==0))
        if choice==0 and not r["negative"]:
            over[strongest or "<blank>"]+=1
        if choice and r["negative"]:
            misses.append(dict(message=r["shown"],seen=line,choice=choice,
                strongest=strongest,logit=score.get(strongest)))
    table=[dict(word=w,denied=deny[w],positive=ok[w],logit=score[w],spurious=over[w])
           for w in sorted(names,key=score.get,reverse=True)]
    return dict(reading=key,over=sum(over.values()),allowed=len(misses),spurious=over,
                inconsistencies=discrepancies,misses=misses,words=table)


def run(args):
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(sources=ck.source(),models=args.models,
              diagnostic=True,labels=True,os_input=False,usd=0,at=now()))
    pad=Pad("cpu")
    for i in (1,2,3):
        sample=ck.private("v2power"+str(i)+"p")/"words_pardon_real.json"
        rows=json.loads(sample.read_text(encoding="utf-8"))["rows"]
        assert len(rows)==4000 and sum(r["negative"] for r in rows)==1000
        for fam in args.models:
            case=fam+str(i)
            net,_=assembly.load(case+"/u000250.pt","cpu")
            report=[diagnose(net,pad,rows,i,k) for k in ("shown","heard")]
            ck.record(folder/(case+".json"),dict(model=case,seed=i,results=report))
            for r in report:
                print(case,r["reading"],r["over"],r["allowed"],r["inconsistencies"],
                      r["spurious"].most_common(5),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--models",nargs="+",default=["v2bar","v2barr"])
    run(cli.parse_args())
