"""Immutable packed streams, deterministic placement and loss masks."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


GROUPS=("chat","fiction","lessons")
SHARES=(7,6,3)
CODE=4095
ANSWER=32768
END=3


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


def read(root,name,alphabet):
    m=json.loads((root/(name+".json")).read_text())
    path=root/(name+".u16")
    if m["name"]!=name or m["alphabet"]!=alphabet or digest(path)!=m["sha256"]:
        raise ValueError("corrupt part")
    a=np.fromfile(path,dtype="<u2")
    if len(a)!=m["tokens"] or a[0]!=0 or a[-1]!=END+ANSWER:
        raise ValueError("bad packed alphabet")
    view=(a>>12)&7
    if name.startswith(("inkpad_","bookmarks_","facing_","pages_","dispatch_","volumes_","errands_")):
        index=(a&CODE)
        valid=(index==2)|((index>=4)&(index<=6))
        if name.startswith(("dispatch_","volumes_","errands_")):
            # A whole dialogue may lack a device. Never hide a single
            # transition, and never accept a view on a lexical contact.
            start=np.flatnonzero(index==0)
            has=np.maximum.reduceat(view,start)>0
            optical=np.repeat(has,np.diff(np.append(start,len(index))))
            if np.any((index>=4)&(index<=7)&~optical):
                raise ValueError("action outside a device visit")
            valid&=optical
        if (view>4).any() or not np.array_equal(view>0,valid):
            raise ValueError("invalid sensory stream")
        if ((index>=4)&(index<=6)&((a&ANSWER)==0)).any():
            raise ValueError("invalid action")
        edge=np.flatnonzero(index==7)
        if len(edge) and (not name.startswith(("bookmarks_","facing_","pages_","dispatch_","volumes_","errands_")) or len(edge)%2):
            raise ValueError("unexpected document boundary")
        if name.startswith(("bookmarks_","facing_","pages_","dispatch_","volumes_","errands_")):
            if not len(edge) or not (view[edge[::2]-1]>0).all():
                raise ValueError("not a current observation")
            inside=np.bitwise_xor.accumulate((index==7).astype(np.uint8))!=0
            inside[edge]=True
            if np.any(inside&((index<7)|((a&ANSWER)!=0))) or (edge[1::2]-edge[::2]<2).any():
                raise ValueError("an observation cannot give an action label")
    elif view.any():
        raise ValueError("unexpected optical contacts")
    if np.count_nonzero(a==0)!=m["documents"]:
        raise ValueError("missing visits")
    return a,m["sha256"]


def read_rivals(root,number,alphabet,paired):
    """Loss-only foil. A nonzero tag can replace one real reply target per visit."""
    name=f"rivals_{number+3:03d}"
    m=json.loads((root/(name+".json")).read_text())
    path=root/(name+".u16")
    if m["name"]!=name or m["alphabet"]!=alphabet or digest(path)!=m["sha256"]:
        raise ValueError("corrupt annotation")
    a=np.fromfile(path,dtype="<u2")
    if m["tokens"]!=len(a) or len(a)!=len(paired) or m["stats"]["labels"]!=1:
        raise ValueError("unaligned training labels")
    sites=np.flatnonzero(a)
    other=a[sites]
    own=paired[sites]&CODE
    if ((other==own)|(other>CODE)|((other<8)&(other!=END))|
        ((own<8)&(own!=END))|((paired[sites]&ANSWER)==0)).any():
        raise ValueError("wrong target")
    boundaries=np.flatnonzero(paired==0)
    owner=np.searchsorted(boundaries,sites,"right")
    if (len(boundaries)!=m["documents"] or len(sites)!=m["stats"]["marked"] or
            10*len(sites)!=7*len(boundaries) or not (np.diff(owner)>0).all()):
        raise ValueError("annotation count or location")
    # Check every contrast is in the last response of its document.
    turns=np.flatnonzero(paired==2)
    if not np.array_equal(np.searchsorted(turns,sites),
                          np.searchsorted(turns,np.append(boundaries,len(a))[owner])):
        raise ValueError("earlier assistant turn")
    return a,m["sha256"]


class Edition:
    def __init__(self,root,device,seed,parts=(1,1,1),copies=1,dev_tokens=16384,mix=False,prose=False,course=False,
                 switch=False,practise=False,pad=False,chronicle=False,bookmark=False,weave=False,facing=False,cast=False,ballad=False,duet=False,scrap=False,paths=False,dispatch=False,rival=False,lantern=False,moor=False,bindery=False):
        self.bytes=torch.tensor(json.loads((root/"bytes.json").read_text()),device=device)
        self.alphabet=digest(root/"alphabet.json")
        self.dev={}
        self.series=[]
        self.device=device
        self.copies=copies
        self.hashes=[self.alphabet,digest(root/"bytes.json")]
        sources=("talk","tales","coaching") if mix else GROUPS
        if course:
            sources=("discuss","chapters","practice")
        if switch:
            sources=("discuss","chapters","switch")
        if pad:
            sources=("discuss","chapters","inkpad")
        if bookmark:
            if not pad:
                raise ValueError("document input requires Pad")
            sources=("discuss","chapters","bookmarks")
        if facing:
            if not bookmark:
                raise ValueError("wider pages require the document port")
            sources=("discuss","chapters","facing")
        if chronicle:
            sources=("discussion","library","changes")
        if weave:
            sources=("dialogues","novellas","counterfacts")
        if cast:
            if not weave:
                raise ValueError("paired practice requires the weave split")
            sources=("dialogues","novellas","castclean")
        if ballad:
            if not cast:
                raise ValueError("length trials require corrected paired lessons")
            sources=("salon","ballads","castclean")
        if duet:
            if not weave or ballad or cast:
                raise ValueError("select one voice curriculum")
            sources=("salon","ballads","voices")
        if scrap:
            if not bookmark or facing:
                raise ValueError("use one page lesson")
            sources=("salon","ballads","pages")
        if dispatch:
            if not scrap:
                raise ValueError("dispatch requires the two-window simulator")
            sources=("salon","ballads","dispatch")
        if bindery:
            if not dispatch or tuple(parts)!=(3,2,3):
                raise ValueError("BINDERY requires the full two-window edition")
            sources=("salon","volumes","errands")
        if paths:
            if not weave or duet or cast:
                raise ValueError("use --weave --paths")
            sources=("salon","ballads","paths")
        if rival:
            if not weave or cast or paths or duet or ballad or dispatch:
                raise ValueError("RIVAL requires the weave split alone")
            sources=("salon","ballads","rivals")
        if lantern:
            if not weave or cast or paths or duet or ballad or dispatch or rival:
                raise ValueError("LANTERN requires the weave split alone")
            sources=("salon","fables","situations")
        if moor:
            if not weave or cast or paths or duet or ballad or dispatch or rival or lantern:
                raise ValueError("MOOR requires only weave")
            sources=("salon","fables","moorings")
        if practise and not switch:
            raise ValueError("missing switch source")
        if int(prose)+int(mix)+int(course)+int(switch)+int(pad)+int(chronicle)+int(weave)>1:
            raise ValueError("separate course only")
        self.shares=(5,6,5) if ballad or lantern else (5,3,8) if weave or scrap else (6,5,5) if chronicle else (8,8,0) if prose else (4,4,8) if practise or pad else SHARES
        for g,source,n,count in zip(GROUPS,sources,parts,self.shares,strict=True):
            a,h=read(root,g+"_dev",self.alphabet)
            self.hashes.append(h)
            panel=65536 if prose and g!="lessons" else dev_tokens
            if len(a)<=panel:
                raise ValueError("short development")
            self.dev[g]=torch.tensor(a[:panel+1].astype(np.int32),device=device)
            if not count:
                if n:
                    raise ValueError("inactive practice stream")
                continue
            if n<1:
                raise ValueError("empty practice stream")
            data=[]
            for i in range(n):
                a,h=read(root,source+"_"+format(i,"03d"),self.alphabet)
                self.hashes.append(h)
                data.append(a)
            if source=="rivals":
                if n!=3:
                    raise ValueError("exactly three lesson parts")
                tags=[]
                for i,a in enumerate(data):
                    b,h=read_rivals(root,i,self.alphabet,a)
                    self.hashes.append(h)
                    tags.append(b)
                self.rivals=torch.tensor(np.concatenate(tags).astype(np.int32),device=device)
            rows=count*copies
            blob=np.concatenate(data)
            starts=np.flatnonzero(blob==0)
            # Stagger initial readers by fractions of a complete visit. Do not
            # sample independent windows across updates or split a turn at rest.
            offsets=starts[((np.arange(rows)+(seed-1)/3)*len(starts)/rows).astype(np.int64)]
            self.series.append((torch.tensor(blob.astype(np.int32),device=device),
                                torch.tensor(offsets,device=device)[:,None]))
        self.mark=hashlib.sha256("".join(self.hashes).encode()).hexdigest()

    def batch(self,step,length):
        t=torch.arange(length+1,device=self.device)[None,:]+step*length
        return torch.cat([a[(p+t)%a.numel()] for a,p in self.series])

    def competitors(self,step,length):
        _,starts=self.series[-1]
        t=torch.arange(1,length+1,device=self.device)[None,:]+step*length
        return self.rivals[(starts+t)%self.rivals.numel()]

    def brief_batch(self,step,length):
        # The context preceding a truncated window affects only loss weights.
        # Reader offsets always start on a fresh document. Suppress wrapped
        # positions before the start of a stream on its very first update.
        t=torch.arange(-5,length+1,device=self.device)[None,:]+step*length
        full=torch.cat([a[(p+t)%a.numel()] for a,p in self.series])
        return full[:,5:],early_reply(full,t>=0)

    def dev_batches(self,name,width,limit=None):
        p=self.dev[name]
        if limit:
            p=p[:limit+1]
        for k in range(0,len(p)-1,width):
            yield p[k:k+width+1][None,:]


def token_cost(out,packed):
    targets=(packed&CODE).long()
    return F.cross_entropy(out.flatten(0,1).float(),targets.flatten(),reduction="none").view_as(packed)


def early_reply(full,valid):
    # Count only the six positions *after* a real assistant boundary. Targets
    # are never shifted into the input to the model.
    recent=(((full[:,:-1]&CODE)==2)&valid[:,:-1]).unfold(1,6,1).any(-1)
    target=full[:,6:]
    return recent&((target&ANSWER)!=0)


def loss_weight(packed,early=None,devices=False):
    ids=packed&CODE
    mask=((ids>=8)|(ids==END)).float()
    if devices:
        mask=mask+((ids>=4)&(ids<=6)&((packed&ANSWER)!=0)).float()
    if early is None:
        return mask
    ending=(((packed&ANSWER)!=0)&(ids==END))
    return mask*torch.where(ending,3.,1.+early.float())


def rival_cost(out,packed,cost,competing,mode):
    """Auxiliary loss on alternate futures. No CPU dynamic shapes or policy inputs."""
    if mode not in ("anvil","wick","rival"):
        raise ValueError("unknown comparison")
    n=competing.shape[0]
    vals=out[-n:]
    valid=(competing!=0).float()
    denom=valid.sum().clamp_min(1)
    wick=(valid*cost[-n:]).sum()/denom
    def at(index):
        return vals.gather(-1,index.long().unsqueeze(-1)).squeeze(-1).float()
    difference=at(packed[-n:]&CODE)-at(competing)
    rival=(valid*F.softplus(2.-difference)).sum()/denom
    return .15*(float(mode=="wick")*wick+float(mode=="rival")*rival)


def train_cost(out,packed,early=None,answers=False,devices=False,competing=None,mode=None):
    loss=token_cost(out,packed)
    mask=loss_weight(packed,early,devices)
    if answers:
        mask=mask*((packed&ANSWER)!=0)
    primary=(loss*mask).sum()/mask.sum().clamp_min(1)
    if not mode:
        return primary
    return primary+rival_cost(out,packed,loss,competing,mode)


@torch.no_grad()
def validate(net,data,amp,chunk=512,limit=None):
    result={}
    net.eval()
    for task in GROUPS:
        state=None
        sums=[]
        for row in data.dev_batches(task,chunk,limit):
            with amp():
                out,state=net((row[:,:-1]&CODE).long(),state)
            y=row[:,1:]
            loss=token_cost(out,y)
            ids=(y&CODE).long()
            counts=data.bytes[ids]
            hit=out.argmax(-1)==ids
            valid=(ids>=8)|(ids==END)
            answer=(y&ANSWER)!=0
            totals=[torch.stack([(loss*m).sum(),(counts*m).sum(),(hit*m).sum(),m.sum()])
                    for m in (valid,answer)]
            sums.append(torch.stack(totals))
        pair=torch.stack(sums).sum(0).tolist()
        result[task]={mode:dict(bpb=cost/nbyte/math.log(2),nll=cost/n,acc=hit/n,
                               correct=int(hit),n=int(n),bytes=int(nbyte))
                      for mode,(cost,nbyte,hit,n) in zip(("all","answer"),pair)}
    net.train()
    return result
