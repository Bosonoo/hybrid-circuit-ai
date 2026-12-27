"""KEYSTONE. Equal-budget five-turn practice with one matched inlet."""
from pathlib import Path
import hashlib, itertools, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as p
from bobbin_teach import torch, nn, u, c, ctl, N
from hemstitch_cases import labelled

import keystone_cases as q
from quarry_teach import voltage,learn_floor,step,SLOTS
from patchwork_teach import PINS as PRIOR

PINS=(
    ("5c329bc0d0c537f9e0b72fd4fcc93bd4c4c0a40fa85a4a0d524eb95bd03b0724",
     "c97cd037900ea8666810f4098c8567a983b596639cbe28153451d8d5785815d5",
     "98df23dba00fd46cfe282d881f7a363b546f499dd1b9646f4406cdbe4fc6d0ec",
     "c038c676e6af832c19e6e27fa37bd237bbb7ca84f613efddad50b878b7df2185"),
    ("1b3d31865e6ff4968cb9283415b3a3459eee56e9e86b9f1eb3602bec77b091b7",
     "8edd6608cc731c85a007509ffae92e62df839f396096910dc789baee88b481cf",
     "f6778b803b360ce62cf6516148b60e729649231b42caeaaad1303a8324ce94e6",
     "74f5951d06ec99ab027779d16146cfb969937948fb67106dd2ddeecd50dcda46"),
    ("37f383aa1da7fc429fc356c864ade4c909e17a0c6666773a91fbd7d6993c4c0f",
     "3f9ae042d5486e424be740a2074b6285778312b72fd429b7f6e7699e1fbf6c1d",
     "e78fe7605ec95391b11fa4977872d09ed699f75789b2fe1d184401112518bb7b",
     "56ae32f42894dc98503a90c6e9b89534d436d161c695be0a7bbb89ca38679093"),
)

def packet(i,j,lex,s,device,arm):
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    # Slots are padded after the last request. Their observations and targets
    # cannot affect an earlier state. The ordinary writer never sees a slot ID.
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0] if req else "Blank." for req in owners])
    width=seen[2].shape[-1]
    destination=torch.full((len(owners),width),width,dtype=torch.long)
    focus=[]; routes=[]; depth=[]
    for k,req in enumerate(owners):
        if req is None:
            focus.append(-100);routes.append(-100);depth.append(-100)
            continue
        line,reply,kind,roles,writes=req
        for a,b in labelled(line,writes)[1]:destination[k,a]=b
        query=bool(roles)and kind!=c.CANCEL
        focus.append(ctl.pattern.findall(line).index(roles[0])if query else -100)
        routes.append(1 if not reply else (2 if kind in c.SHORT or kind==p.WORD else 0))
        depth.append(int(kind=="place") if kind in c.SHORT else -100)
    def to_gpu(a):return a.to(device)
    info=tuple(map(to_gpu,seen))
    targets=(to_gpu(destination),*(torch.tensor(v,device=device)for v in (focus,routes,depth)))
    # Equivalent to the unpadded labels in batch order, including each stop.
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,targets,marker


def check_manifest(rows,i,arm):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    k=2*q.ARMS.index(arm)
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1][k:k+2]
