"""WORDLENS. Examination only. Target-dependent arms can never be used to act."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cell import (sheets,ROWS,KEY,DIGITS,LINES,TOTAL,ascii_light)
from bookendr_cell import narrow,LIMIT
from marginalia_cell import GAIN
from turnpage_cell import RELEASE,handback
from recto_cases import tokens

ARMS=("blend","winner","marked","blend_end","winner_end","marked_end","wrong_end")
REPLAY="winner_end"


def indices(evidence,present):
    peak=evidence.amax(1)
    unique=(evidence==peak[:,None]).sum(1).eq(1) & peak.gt(0.)
    winners=evidence.argmax(1)
    good=unique & present.gather(1,winners[:,None])[:,0]
    return torch.where(good,winners,-1)


def designate(shares,goals,present,which):
    # A separate diagnostic branch. Only the supplied-row arms use goals.
    if which=="blend":
        return torch.full((len(shares),),-1,dtype=torch.long)
    if which=="winner":
        return indices(shares,present)
    if which=="marked":
        use=goals & present
    else:
        assert which=="wrong"
        use=~goals & present & (goals & present).any(1,keepdim=True)
    return torch.where(use.any(1),use.int().argmax(1),-1)


def replace(reading,bank,rows):
    selected=torch.nn.functional.one_hot(rows.clamp_min(0),ROWS).to(bank.dtype)
    change=rows.ge(0)
    shards=bank[:,:,KEY:].reshape(-1,ROWS,DIGITS*LINES)
    found=torch.bmm(selected[:,None],shards).view(-1,DIGITS,LINES)
    value=torch.where(change[:,None,None],found,reading.value)
    shares=torch.where(change[:,None],selected,reading.evidence)
    level=torch.where(change,torch.ones_like(reading.level),reading.level)
    return reading._replace(value=value,evidence=shares,level=level)


def boot(field,stage,bank,raw,held):
    ordinary,body,_=stage
    seen=raw._replace(release=torch.full_like(raw.release,-RELEASE if held else RELEASE))
    if not held:
        seen=handback(seen,field.currents)
    seen=seen._replace(enable=torch.full_like(seen.enable,GAIN))
    logits=field.combine(ordinary,field.currents(seen),0)
    item=(bank.flatten(1),seen.value.flatten(1),seen.enable[:,None],
        seen.release[:,None],seen.level[:,None].gt(0.).float())
    return logits,body+(item,)


def inspect(writer,stage,images,draft,words):
    # Measurements are made before any examiner override.
    limit=LIMIT if draft else ROWS
    eye=sheets([writer.pins.encode(q) for q in images])
    bank=writer.field.deposit(*(narrow(*eye) if draft else eye))
    raw=writer.field.read(bank,stage[2])
    present=bank[:,:,KEY].ne(0)
    assert (eye.pieces[:,:limit,0].ne(0)==present[:,:limit]).all()
    assert not present[:,limit:].any()
    goals=torch.zeros_like(present)
    top=indices(raw.evidence,present)
    signals=writer.field.currents(raw)[0]
    rows=[]
    for j,image in enumerate(images):
        printed=tokens((image+32).astype('uint8').tobytes().decode("ascii"))
        name=words[j]
        placed=[k for k,w in enumerate(printed[:limit]) if w==name]
        assert int(present[j].sum())==min(limit,len(printed))
        use=bool(name and placed)
        goals[j,placed]=True
        spelling=leading=fits=False
        rank=0
        peak=float(raw.evidence[j].max())
        if use:
            ids=writer.pins.lexeme(ascii_light(name))+[3]
            assert eye.pieces[j,placed[0]].tolist()==(ids+[0]*DIGITS)[:DIGITS]
            fits=len(ids)<=DIGITS
            rank=1+int((raw.evidence[j]>raw.evidence[j,placed].max()).sum())
            vals,choices=signals[j,:len(ids)].topk(2,1)
            leading=bool(vals[0,0]>vals[0,1] and int(choices[0,0])==ids[0])
            spelling=bool(fits and (vals[:,0]>vals[:,1]).all() and choices[:,0].tolist()==ids)
        rows.append(dict(visible=int(name in printed),retained=int(use),slots=len(placed),
            width=int(fits),best=int(top[j]),rank=rank,strongest=int(int(top[j]) in placed),
            peak=peak,share=float(raw.evidence[j,placed].sum()),first=int(leading),
            stopword=int(spelling),held=int(present[j].sum()),valid=int(bool(name))))
    return bank,raw,present,goals,rows
