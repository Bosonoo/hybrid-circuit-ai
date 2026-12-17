"""R3ASK. Reuse the existing outputs on two conditional views of one state."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from settle_cell import Settled,record,numeric,OUT,TAGS,WAIT,checksum
from turn_core import ASK,REPORT,DECLINE

CODE="R3ASK"
READS=("joint","unfiltered","unlit","third")


def options(net,st,forecast,method="joint"):
    """Two ports share the same spelling and pen weights.

    Present alternatives in left-to-right screen order. The enclosing
    question wording and number of alternatives are supplied by design.
    """
    assert method in READS
    rank=forecast.argsort(dim=-1,descending=True,stable=True)
    slot=rank[:,[0,2] if method=="third" else [0,1]].sort(-1).values
    x=st.sensory.links
    letters=x[...,:16]
    pins=st.image.unflatten(-1,(4,16)).transpose(1,2)
    unit=lambda z:F.normalize(z,dim=-1,eps=1.e-5)
    dots=unit(letters) @ unit(pins).transpose(-1,-2)
    currents=(18.*dots).softmax(-1)
    active=st.charge*x[...,-1].clamp(0.,1.)
    result=[]
    for j in range(2):
        selected=slot[:,j]
        port=F.one_hot(selected.clamp_max(2),3).to(dots.dtype)
        mask=(currents*port[:,None,None,:]).sum(-1)
        charge=active*mask if method!="unfiltered" else active
        if method=="unlit":
            charge=torch.zeros_like(charge)
        # Only this instantaneous read is normalized. Neither the flowing
        # charge nor any association on the live state is overwritten.
        q=charge/charge.sum(-1,keepdim=True).clamp_min(.00001)
        output=net.output(st._replace(charge=q))
        col,word,ink=(k.argmax(-1) for k in output)
        record_row=torch.cat((selected[:,None],col[:,None],word,ink),1)
        result.append(record_row)
    return torch.stack(result,1)


def formatted(x,action):
    # Words are raw model outputs. Keep invalid or unprintable options out
    # of the visible question. There is no access to an answer list here.
    from gesture_world import words
    if action!=ASK:
        return ""
    content=[]
    for row in x.tolist():
        slot,point=row[:2]
        name=words(row[2:5])
        if slot>=3 or point!=slot or len(name)!=3 or not name.isalpha():
            return "One more clue?"
        content.append(name)
    if content[0]==content[1]:
        return "One more clue?"
    return "Do you mean "+content[0]+" or "+content[1]+"?"
