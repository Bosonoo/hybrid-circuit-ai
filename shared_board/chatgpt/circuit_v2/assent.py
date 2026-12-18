"""A low-dimensional current for voluntary personal writes only.

Reconstruct the pre-address spelling and final symbol from the span of
positive practice currents. Residual energy can inhibit a write. It cannot
supply a positive decision, action, name or replacement colour.
"""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch import nn
from alias_memory import Alias,ROWS,START,STOP,archive,signals,prefix
import alias_school as school
import assembly
import checkpoint as ck
import contract as io
from core import VOCAB
from page import header
from paint_proof import sample
from paper_window import Pad
from prism import Prism
from trainer import now
import twin
from visit_full import fp,write
from weave import M,replay
from word_contact import identify,unpack

RANK=4
WIDTH=M-1+VOCAB
THRESHOLD=.40
TRAIN=14611159


def support(x):
    _,v,t=torch.linalg.svd(x.double(),full_matrices=False)
    mask=v>.0001
    return t[mask].float().contiguous(),v


class Assent(Prism):
    def __init__(self,seed):
        super().__init__(seed)
        self.basis=nn.Parameter(torch.zeros(RANK,WIDTH),requires_grad=False)

    def distance(self,q):
        return (q-(q @ self.basis.T) @ self.basis).norm(dim=1,keepdim=True)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        out,new,p=super(Alias,self).tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        old=unpack(st.retina)
        x,last,_,ready,_=unpack(new.retina)
        owner=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        edge=(ready>.5)&(old[3]<.5)&owner&obs.fresh[:,None]
        key=twin.contacts(x)
        before_name=prefix(x)
        save,read,allow=(self.enrol(before_name)>.80).split(1,1)
        framed,_=sample(obs.pixels,obs.pixels[:,:,0,0])
        pixels=obs.pixels[:,:,6:12,108:120].mean((2,3))
        before=archive(st)
        known=self.distance(torch.cat((before_name,last),1))<=THRESHOLD
        confirmed=edge&save&~read&framed&known
        permitted=edge&read&allow&~save
        weights=self.field.acquire(before,key,pixels,confirmed,permitted)
        familiar,spectrum,_,_=self.field.response(before,key)
        currents=torch.cat((read,allow,familiar,spectrum),1)
        saved=torch.where(edge,currents,signals(st))*ready
        flat=new.slow[:,:ROWS].flatten(1)
        fast=torch.cat((flat[:,:START],saved,flat[:,STOP:]),1)
        updated=torch.cat((fast.reshape_as(before),weights),1)
        return out,new._replace(slow=updated),p


@torch.no_grad()
def fit(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Prism
    seed=parent.core.seed
    src=ck.source()
    for m in ("prism","alias_memory","alias_school","alias_center","twin",
              "desk","rearm","fine","paperlight","flow","rimlight","weave","word_contact","contract"):
        assert d["sources"][m+".py"]==src[m+".py"],m
    proof=json.loads((ck.locate(a.checkpoint).parent/"prism.json").read_bytes())
    assert proof["verified"] and proof["sha256"]==fp(a.checkpoint)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_assent")
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm="assent",
            solves=1,updates=0,os_input=False,usd=0,origin=TRAIN+seed,threshold=THRESHOLD)
    ck.record(folder/"settings.json",dict(**info,at=now(),config=asdict(cfg),sources=src))
    pad=Pad("cpu")
    words=school.invented(TRAIN+seed,32,"train")
    lines=[form.format(name) for form in school.SHOW for name in words]
    terminal=torch.tensor([pad.encode(v)[-1] for v in lines])
    q=torch.cat((prefix(replay(parent,pad,lines)),
                 torch.nn.functional.one_hot(terminal,VOCAB).float()),1)
    b,s=support(q)
    assert b.shape==(RANK,WIDTH)
    model=Assent(seed).eval()
    missing,unexpected=model.load_state_dict(parent.state_dict(),strict=False)
    assert missing==["basis"] and not unexpected
    model.basis.copy_(b)
    model.core.refresh()
    distances=model.distance(q)
    stats=dict(n=len(q),direct=True,rank=len(b),coefficients=b.numel(),max_error=float(distances.max()),
               accepted=int((distances<=THRESHOLD).sum()),singular=s[:RANK+2].tolist())
    obj=dict(d,config=asdict(cfg),model=model.state_dict(),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,check=assembly.load(pt,"cpu")
    assert type(restored) is Assent
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(check[k],obj[k])==0.,k
    for k,v in parent.state_dict().items():
        assert torch.equal(check["model"][k],v),k
    ck.record(folder/"assent.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
                 dimensions=restored.dimensions(restored.initial(1)),practice=stats))
    print(pt,stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    from assent import fit as train
    train(cli.parse_args())
