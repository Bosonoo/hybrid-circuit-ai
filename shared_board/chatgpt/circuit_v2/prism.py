"""Calibrated personal recall, optical correction and local competition.

No extra policy. The role, motor, keyboard and colour outputs all advance
through one transition. Glass keeps the distributed update for comparison.
"""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_center import Centered
from alias_memory import Alias,ROWS,START,STOP,archive,signals,prefix
import assembly
import checkpoint as ck
import contract as io
from page import header
from paint_proof import sample
from rimlight import Lumen
from trainer import now
import twin
from visit_full import fp,write
from word_contact import identify,unpack


class Glass(Centered,Lumen):
    """The bounded distributed projection plus the same optical changes."""


class Prism(Glass):
    field=twin.Twin()

    def tick(self,obs,st,text=None,valid=None,cut=False):
        # Bypass the *distributed* write only. The learned family, visual
        # prediction and pressure still use the same source and actuators.
        out,new,p=super(Alias,self).tick(obs,st,text,valid,cut)
        if cut:
            return out,new,p
        old=unpack(st.retina)
        x,_,_,ready,_=unpack(new.retina)
        owner=header(obs.pixels)[:,None]&identify(p.local[:,5,0].flatten(1))
        edge=(ready>.5)&(old[3]<.5)&owner&obs.fresh[:,None]
        key=twin.contacts(x)
        save,read,allow=(self.enrol(prefix(x))>.80).split(1,1)
        framed,_=sample(obs.pixels,obs.pixels[:,:,0,0])
        pixels=obs.pixels[:,:,6:12,108:120].mean((2,3))
        before=archive(st)
        confirmed=edge&save&~read&framed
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
def assemble(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    reference,other=assembly.load(a.optical,"cpu")
    seed=parent.core.seed
    assert type(parent) is Centered and type(reference) is Lumen
    assert seed==reference.core.seed
    src=ck.source()
    for mod in ("desk","rearm","mini_windows","weave","word_contact","duet","content",
                 "fine","paint_proof","contract","desk_test","desk_grade","desk_ui","paperlight"):
        k=mod+".py"
        assert src[k]==d["sources"][k]==other["sources"][k],k
    for k in ("alias_memory.py","alias_school.py","alias_center.py"):
        assert src[k]==d["sources"][k],k
    for k in ("flow.py","rimlight.py"):
        assert src[k]==other["sources"][k],k
    for f,k in ((a.checkpoint,"centered"),(a.optical,"rimlight")):
        proof=json.loads((ck.locate(f).parent/(k+".json")).read_bytes())
        assert proof["verified"] and proof["sha256"]==fp(f)
    # The optical change introduces no new fit. Check this directly.
    for k,v in other["model"].items():
        assert torch.equal(v,d["model"][k]),k
    assert d["model"].keys()-other["model"].keys()=={"enrol.weight"}
    assert not archive(d["ctx"]["live"]).any()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_"+a.arm)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    info=dict(seed=seed,parent=a.checkpoint,digest=fp(a.checkpoint),device="cpu",arm=a.arm,
              reference=a.optical,checked_digest=fp(a.optical),
              solves=0,updates=0,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src,config=asdict(cfg)))
    obj=dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=src,traces=info)
    pt=write(folder,"u000250",obj)
    restored,saved=assembly.load(pt,"cpu")
    assert type(restored) is (Prism if a.arm=="prism" else Glass)
    for k in ("ctx","scene","stream_position","optimizer","scheduler","random","model"):
        assert ck.differences(saved[k],d[k])==0.,k
    dims=restored.dimensions(restored.initial(1))
    ck.record(folder/"prism.json",dict(**info,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=dims))
    print(pt,dims,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--optical",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--arm",choices=("glass","prism"),required=True)
    from prism import assemble as run
    run(p.parse_args())
