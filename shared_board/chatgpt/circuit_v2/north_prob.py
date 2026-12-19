"""Offline NORTH measurement. Alternatives never reach a model in free use."""
from pathlib import Path
import argparse
import json
import math
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_pack import ROOT,ALPHABET
from north_cases import cases,FAMILIES
from north_scores import PACKET
from book_reply import where
from book_stream import digest
from book_train import make,assign
from tokenizers import Tokenizer
import torch

TASKS=FAMILIES[:8]


def trace(input_ids,history):
    """Replay just what Reader.generate consumed before the final reply."""
    symbols=[0]
    for j,(question,(end,words)) in enumerate(zip(input_ids,history,strict=True)):
        symbols.extend([1,*question,3,2])
        if j+1==len(history):
            break
        symbols.extend(words)
        if end=="end":
            symbols.append(3)
    return symbols


def alternatives(codec,task,refs):
    choices=refs if task in ("count","transfer") else refs[:1]
    options=[]
    for ref in choices:
        word=ref[:1].upper()+ref[1:]+"."
        ids=[i+8 for i in codec.encode(word).ids]
        assert codec.decode([i-8 for i in ids])==word and max(ids)<4096
        options.append(ids+[3])
    return options


def total(xs):
    high=max(xs)
    return high+math.log(sum(math.exp(p-high) for p in xs))


def visit_groups(questions,answers,codec):
    suite=list(zip(cases(),questions,answers,strict=True))
    for p in range(0,len(suite),2):
        pair=suite[p:p+2]
        if pair[0][0][0] not in TASKS:
            continue
        for pos,(item,inputs,row) in enumerate(pair):
            task,j,k,qs,gold=item
            assert pos==k and all(z[0][:2]==(task,j) for z in pair)
            assert len(qs)==len(row)
            yield dict(task=task,world=j,side=k,history=trace(inputs,row),
                       forms=[alternatives(codec,task,q[0][-1]) for q in pair],
                       earlier=any(code!="end" for code,_ in row[:-1]),last=row[-1])


def state_pick(s,index):
    return tuple(tuple(x.index_select(0,index) for x in layer) for layer in s)


@torch.inference_mode()
def score_batch(model,batch):
    """Fork each final state. Include the probability of ending after the period."""
    width=max(len(x["history"]) for x in batch)
    inp=torch.tensor([[0]*(width-len(x["history"]))+x["history"] for x in batch])
    logits,prev=model(inp)
    initial=logits[:,-1].clone()
    del logits
    options=[(i,j,a) for i,row in enumerate(batch) for j,forms in enumerate(row["forms"]) for a in forms]
    index=torch.tensor([i for i,j,a in options])
    logits=initial.index_select(0,index)
    prev=state_pick(prev,index)
    longest=max(len(a) for i,j,a in options)
    seq=torch.tensor([a+[-1]*(longest-len(a)) for i,j,a in options])
    scores=torch.zeros(len(options),dtype=torch.float64)
    for i,goal in enumerate(seq.unbind(1)):
        active=goal>=0
        logp=logits.double().log_softmax(-1)
        scores+=torch.where(active,logp.gather(1,goal.clamp_min(0)[:,None])[:,0],0.)
        if i+1<longest:
            logits,keep=model(goal.clamp_min(0)[:,None],prev)
            prev=where(active,keep,prev)
            logits=logits[:,0]
    values=[[[],[]] for x in batch]
    for (i,j,a),v in zip(options,scores.tolist(),strict=True):
        values[i][j].append(v)
    rows=[]
    for x,w,first in zip(batch,values,initial.argmax(-1).tolist(),strict=True):
        kind,words=x["last"]
        expected=words[0] if words else 3 if kind=="end" else None
        mismatch=first!=expected if expected is not None else first>=8 or first==3
        rows.append(dict(task=x["task"],world=x["world"],side=x["side"],earlier=x["earlier"],
                         mismatch=mismatch,scores=w))
    return rows


def examine(folder,name,device_batch):
    begin=time.monotonic()
    dest=folder/("prob_"+name+".json")
    if dest.exists():
        raise FileExistsError("measure once")
    parent=folder/("north_"+name+".json")
    meta=json.loads((folder/(name+".json")).read_bytes())
    north=json.loads(parent.read_bytes())
    q=ROOT/"north.json"
    a=ROOT/"edition1"/"alphabet.json"
    conf=meta["plan"]["config"]
    weights=folder/(name+".f32")
    assert digest(weights)==north["weights"]==meta["progress"][-1]["sha256"]
    assert digest(a)==conf["alphabet"]==ALPHABET and digest(q)==north["packet"]==PACKET
    net=make(conf["kind"],conf["size"],False)
    assign(weights,net)
    net.eval()
    codec=Tokenizer.from_file(str(a))
    suite=list(visit_groups(json.loads(q.read_bytes())["questions"],north["rows"],codec))
    rows=[]
    for i in range(0,len(suite),device_batch):
        rows.extend(score_batch(net,suite[i:i+device_batch]))
    assert len(rows)==512
    out=dict(run=name,weights=north["weights"],source=digest(parent),packet=PACKET,batch=device_batch,
             rows=rows,seconds=time.monotonic()-begin)
    with dest.open("x",encoding="ascii") as f:
        json.dump(out,f,allow_nan=False,separators=(",",":"))
    print(name,len(rows),"different first symbol",sum(r["mismatch"] for r in rows),round(out["seconds"],2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--batch",type=int,default=12,choices=[4,8,12,16])
    args=parser.parse_args()
    torch.set_num_threads(1)
    assert re.fullmatch(r"[a-z]+(?:base|wide|large)[1-3]",args.run)
    paths=list(ROOT.parent.glob("v2workspace*/north_"+args.run+".json"))
    assert len(paths)==1
    examine(paths[0].parent,args.run,args.batch)
