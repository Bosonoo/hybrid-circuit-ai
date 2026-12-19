"""Where does an interrupted conversation fail? Matched changes at reply edges."""
from pathlib import Path
from random import Random
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

from desk_words import case,development,GROUPS


def letters():
    rng=Random(158047)
    used=set()
    pairs=[]
    for task in GROUPS:
        i=0
        while i<64:
            alt=Random()
            alt.setstate(rng.getstate())
            turns=case(rng,task,True)
            practised=case(alt,task,False)
            if any(tuple(t) in used for t in turns):
                continue
            for real,control in zip(turns,practised):
                if task=="resume":
                    assert control[-1]==real[-1] and control[3]==real[3]
                    pairs.append((real,control))
                used.add(tuple(real))
                i+=1
    assert [x[0] for x in pairs]==[v for task,_,v in development() if task=="resume"]
    return pairs


def prepare(opts):
    import hashlib
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(opts.alphabet))
    items=letters()
    def label(q):
        return [k+8 for k in codec.encode(q).ids]
    sides=[[[label(w) for _,w in v[index]] for v in items] for index in range(2)]
    return dict(sides=sides,alphabet=hashlib.sha256(opts.alphabet.read_bytes()).hexdigest())


def run(opts):
    import torch
    from book_train import make,assign,digest,setup
    from book_reply import Reader
    import torch.nn.functional as F
    t=time.monotonic()
    pairs=json.loads(opts.cases.read_bytes())
    config=json.loads((opts.run/"plan.json").read_bytes())["config"]
    assert pairs["alphabet"]==config["alphabet"]
    setup(opts.device,config["seed"])
    net=make(config["kind"],config["size"],False)
    wt=opts.run/"parameters.f32"
    assign(wt,net)
    class NoText(Reader):
        def __init__(self):
            self.net=net.to(opts.device).eval()
            self.device=opts.device
            self.seed=config["seed"]
        def decode(self,tokens):
            return tokens
    policy=NoText()
    trials=[]
    with torch.inference_mode():
        for wording,visits in enumerate(pairs["sides"]):
            # Score both sibling answers as possible continuations of each
            # prompt. No candidate answer enters a free generation path.
            scores=[]
            for n in (0,1,2):
                lines=[]
                for i,v in enumerate(visits):
                    stem=[0]+[u for j,row in enumerate(v[:n*2+1]) for u in [1+j%2,*row,3]]+[2]
                    for gold in (v[2*n+1],visits[i^1][2*n+1]):
                        lines.append((stem,gold+[3]))
                width=max(len(p)+len(g) for p,g in lines)
                inp=torch.tensor([[0]*(width-len(p)-len(g))+p+g for p,g in lines],device=opts.device)
                keep=torch.tensor([[False]*(width-len(g)-1)+[True]*len(g) for p,g in lines],device=opts.device)
                logits=net(inp[:,:-1])[0]
                costs=F.cross_entropy(logits.transpose(1,2),inp[:,1:],reduction="none")*keep
                logp=(-costs.sum(-1)).view(64,2)
                selected=logits.argmax(-1)
                at=keep.long().argmax(-1)
                row=torch.arange(len(at),device=opts.device)
                first=(selected[row,at]==inp[row,at+1])[::2]
                scores.append(dict(first=int(first.sum()),mean_nll=float(-logp[:,0].mean()),
                                   preferred=int((logp[:,0]>logp[:,1]).sum()),
                                   different=sum(v[n*2+1]!=visits[i^1][n*2+1] for i,v in enumerate(visits))))
            for fix_a,fix_b in ((False,False),(True,False),(False,True),(True,True)):
                network=None
                rows=[[] for _ in visits]
                prior=[]
                for n,forced in enumerate((fix_a,fix_b,False)):
                    starts=[([0] if network is None else [])+[1,*v[2*n],3,2] for v in visits]
                    if forced:
                        _,network=policy.advance([p+v[2*n+1]+[3] for p,v in zip(starts,visits)],network)
                        replies=[dict(text=v[2*n+1],reason="given") for v in visits]
                    else:
                        replies,network=policy.generate(starts,network)
                    for row,reply in zip(rows,replies):
                        row.append([reply["reason"],reply["text"]])
                trials.append(dict(familiar=wording,ack=fix_a,aside=fix_b,likelihood=scores,rows=rows))
    return dict(sha256=digest(wt),questions=digest(opts.cases),seconds=time.monotonic()-t,results=trials)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","run"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--cases",type=Path)
    p.add_argument("--alphabet",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    obj=(run if args.action=="run" else prepare)(args)
    with args.out.open("x",encoding="utf8") as handle:
        json.dump(obj,handle,separators=(",",":"),allow_nan=False)
