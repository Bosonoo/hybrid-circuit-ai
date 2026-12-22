"""STORYGLASS. Single pre-access current and one common free spelling pathway."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyleaf_cell as trace
import nearline_cell as page
import byheart_cell as gain
from inset_cell import sheets,Reading,DIGITS,LINES,KEY
from turnpage_cell import handback

TRAIN=("choose","confidence","agreement","wording","shuffled")
LEVEL=10.


def columns(x,matching):
    # Two question measurements, five output readings and one provisional match.
    assert x.shape==(len(matching),7)
    return {"choose":gain.signals(x,matching),"agreement":matching[:,None],
            "wording":x[:,:2],"confidence":x,"shuffled":gain.signals(x,matching)}


def adjust(x,matching,change,random_seed):
    order=np.random.default_rng(random_seed).permutation(len(x))
    v=columns(x,matching)
    return {k:gain.fit(v[k],change[order] if k=="shuffled" else change).tolist() for k in TRAIN}


def choice(x,matching,exchanged,fit,old):
    v=columns(x,matching)
    scores={k:gain.predict(v[k],np.array(fit[k])) for k in TRAIN}
    scores["exchange"]=gain.predict(gain.signals(x,exchanged),np.array(fit["choose"]))
    scores["prior"]=old
    for name in ("all","never","first","old"):
        scores[name]=np.full(len(x),-1. if name=="never" else 1.)
    assert all(np.isfinite(a).all() for a in scores.values())
    return [{k:float(a[j]) for k,a in scores.items()} for j in range(len(x))]


def forecast(author,stage,x,rails,first,peer,old):
    think,steps=trace.preview(author,stage)
    z=trace.signature(rails,[v["text"] for v in think])
    earlier,matching=trace.current(x.numpy(),first,z,old)
    exchanged=trace.alignment(peer[:,:-1],z)
    return [dict(trace=row.tolist(),match=float(matching[j]),opposite=float(exchanged[j]),
                 prior=float(earlier[j]),effort=steps[j]) for j,row in enumerate(x)]


def observe(author,stage,permit,peek,reader,head,mode):
    # The response arm can see only the result of granted calls. The same signs
    # and output alphabet as the parent, including the free continuation after stop.
    assert mode in ("joint","first")
    original,body,_=stage
    assert len(original)==len(permit) and permit.dtype==torch.bool
    blank=np.empty(0,dtype=np.int16)
    inputs=[peek(j) if bool(want) else blank for j,want in enumerate(permit)]
    seen=sheets([author.pins.encode(t) for t in inputs])
    signals=np.stack([page.body.features((v+32).astype(np.uint8).tobytes().decode("ascii")) for v in inputs])
    table=author.field.deposit(*seen)
    x=torch.from_numpy(signals)
    assert torch.equal(seen.x[:,:page.body.LIMIT,-1],x[:,:,-1])
    assert not table[~permit].ne(0).any()
    weights=page.project(reader,x,mode,head)
    values=table[:,:page.body.LIMIT,KEY:]
    word=torch.bmm(weights[:,None],values).view(-1,DIGITS,LINES)
    gate=permit.float()*LEVEL
    level=word[:,0].abs().mean(1)
    item=handback(Reading(word,weights,gate,gate,level),author.field.currents)
    scores=author.field.combine(original,author.field.currents(item),0)
    silent=item.level.eq(0.)
    assert torch.equal(scores[silent],original[silent])
    current=(table.flatten(1),item.value.flatten(1),gate[:,None],gate[:,None],
             item.level.gt(0.)[:,None].float())
    return (scores,body+(current,)),weights
