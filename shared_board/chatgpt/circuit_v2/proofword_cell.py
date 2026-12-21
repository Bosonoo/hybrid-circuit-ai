"""PROOFWORD. Before committing, expose the already drawn piece's spelling to the check contact."""
import re
import torch
import sidelight_cell as old
import sidelight_lessons as task
import sidelightr_cell as earlier
from sidelightr_cell import SPLITS,decks
from sidelight_open import step_choice
from midstream_run import TEMP

SALT=8397901
COUNT=74
ARMS=("expected","shuffled","attempt")


def pins(reader,mask):
    rails,_,lex=earlier.pins(reader,mask)
    words=[reader.decode([j]) if j>=8 and mask[j] else "" for j in range(4096)]
    letters=torch.tensor([bool(re.search("[A-Za-z]$",w)) for w in words],dtype=torch.float64)
    attached=torch.tensor([bool(re.match("[a-z]",w)) for w in words],dtype=torch.float64)
    table=torch.cat((rails,attached[:,None]),1)
    valid=mask.nonzero().flatten()
    shuffled=table.clone()
    g=torch.Generator().manual_seed(SALT+8192)
    shuffled[valid]=table[valid[torch.randperm(len(valid),generator=g)]]
    return rails,lex,letters,table,shuffled


def activity(logits,mask,rails,previous,noise):
    broad,lex,letters,table,shuffled=rails
    x,p=old.signals(logits,mask,broad)
    ids,_=step_choice(logits,mask,noise)
    distribution=(logits.float().masked_fill(~mask,-torch.inf).double()/TEMP).softmax(-1)
    common=torch.cat((x,p.matmul(lex)),1)
    last=letters[previous,None]
    columns=(distribution.matmul(table),shuffled[ids],table[ids])
    def join(values):
        features=torch.cat((common,values,last,last*values[:,7:8]),1)
        assert features.shape==(len(logits),len(old.FEATURES)+COUNT)
        return features
    return {k:join(v) for k,v in zip(ARMS,columns,strict=True)},ids


def labels(ids,good,desired):
    mismatch=int(good>=0 and int(ids[good])!=desired)
    y=torch.zeros(len(ids),dtype=torch.float64)
    if mismatch:
        y[good]=1.
    return y,good if mismatch else -1


def readings(r,mask,rails,lessons,split):
    result={k:[] for k in ARMS}
    sites=[]
    g=torch.Generator().manual_seed(SALT+173*SPLITS.index(split))
    for j in range(0,len(lessons),6):
        group=lessons[j:j+6]
        ids=[task.encode(r,x) for x in group]
        span=max(len(t[0]) for t in ids)
        tokens=torch.tensor([v[0]+[3]*(span-len(v[0])) for v in ids])
        logits,_=r.net(tokens)
        assert logits.shape==(len(ids),span,4096)
        for rec,z,(seq,start,good,desired) in zip(group,logits,ids,strict=True):
            previous=torch.tensor(seq[start:])
            u=torch.rand(len(previous),generator=g,dtype=torch.float64)
            assert (good>=0)==bool(rec["target"])
            codes,choice=activity(z[start:len(seq)],mask,rails,previous,u)
            y,want=labels(choice,good,desired)
            sites.append(good)
            for arm in ARMS:
                result[arm].append((codes[arm],y,want))
    return result,sites


def stats(data,w,v,sites):
    summary,details=earlier.stats(data,w,v)
    for r,pos in zip(details,sites,strict=True):
        r["label"]=pos
        r["unneeded"]=int(pos>=0 and r["need"]<0 and r["first"]==pos)
        r["elsewhere"]=r["wrong"]-r["unneeded"]
    summary["correct_sites"]=sum(j>=0 for j in sites)-summary["possible"]
    summary["unneeded"]=sum(d["unneeded"] for d in details)
    summary["elsewhere"]=sum(d["elsewhere"] for d in details)
    summary["gate"]=int(summary["hit"]>=12 and summary["false"]<=2)
    return summary,details


def headway(summary):
    return earlier.headway(summary)
