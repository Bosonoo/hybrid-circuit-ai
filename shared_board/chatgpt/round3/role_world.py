"""R3ROLE. An extra word is a name on the board or absent from the command."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_world import scene,Packet,message,ABC
from lex_cell import fingerprint

SALTS=(869599,273097)
N=96
LESSONS=("clear","source","destination","double","same")
STYLES=("before","reverse","end","gap")


def name(t):
    return "".join(ABC[x] for x in t if x)


def text(rows):
    n=len(rows)
    return message([[s] for s in rows],torch.zeros(n,1,15,45,3))


def make_words(d,task):
    w=d.w
    # The generator uses the ordinary forward request to set up new
    # sentences. Only the literal words, pixels and film reach the model.
    terms=[[name(t) for t in row] for row in w.events.tokens[:,10].tolist()]
    labels=[[],[]]
    lines={k:[] for k in STYLES}
    for q in terms:
        v,x,y=q[0],q[4],q[6]
        assert x!=y and v not in (x,y)
        labels[0].append(x if task in ("source","double","same") else "zup")
        labels[1].append(y if task in ("destination","double","same") else "zal")
        if task=="same":
            v=y
        lines["before"].append(f"{v} the link from {x} to {y}.")
        lines["reverse"].append(f"please {v} the path to {y} from {x}.")
        lines["end"].append(f"from {x} to {y} please {v} this link.")
        lines["gap"].append(f"please {v} from the {x} to the {y}.")
    lessons=[text([f"Please {s} this canvas." for s in v]) for v in labels]
    film=d.film[:,:2].clone()
    film[:,:,0]=w.films[:,10:11,0]
    # Both extra verbs have the opposite meaning to the original one.
    opposite=~w.permanent[:,0].bool()
    film[:,:,4]=torch.where(opposite[:,None,None],film[:,:,3],film[:,:,1])
    assert (film[:,:,3]!=film[:,:,1]).any(-1).all()
    requests={k:text(q) for k,q in lines.items()}
    return lessons,film,requests


def replace(w,p):
    packet=Packet(*(x.clone() for x in w.events))
    for dst,src in zip(packet[:2],p[:2],strict=True):
        dst[:,10:11]=src
    return w._replace(events=packet)


def proof(ws):
    lessons,film,requests=ws
    return fingerprint((*(p.tokens for p in lessons),film,*(p.tokens for p in requests.values())))
