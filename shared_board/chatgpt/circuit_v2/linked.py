"""Fit-free integration of individually trained electrical contacts.

One call to the CFB transition and one returned live state. The loader
checks parent tensors once. The model retains no parent networks or
external state. A fit checkpoint records inherited optimizer history
only by reference, so it cannot be used to continue an unrelated fit.
"""
from dataclasses import replace,asdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from barrier import Barrier
from bearing import Bearing
import checkpoint as ck
from coincidence import CoincidentEye
import contract as io
from inhibit import LocalEye
from pen import Pen
from rise import Onset,Rise
from tile_margin import MarginContact
from trainer import now
from visit_full import write,fp


class LinkedEye(LocalEye,CoincidentEye):
    """One sampler. The glyph trace, permission and pressure share it."""


class Linked(Onset,MarginContact,Pen,Barrier):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=LinkedEye()


class Axis(Linked):
    """Optical heading control. The only difference from Linked."""
    features=Bearing.features
    activity=Bearing.activity


def same(a,b):
    if a.dtype!=b.dtype or a.shape!=b.shape:
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                       b.contiguous().reshape(-1).view(torch.uint8))


def parents(direction,permission,hand):
    if len({model.core.seed for model in (direction,permission,hand)})!=1:
        raise ValueError("Seed mismatch")
    d,p,h=[model.state_dict() for model in (direction,permission,hand)]
    assert set(d)-set(p)=={"pole","tip.weight","tip.bias"}
    assert not set(p)-set(d)
    assert set(h)-set(p)=={"threshold"}
    assert set(p)-set(h)=={"phase_gain","retina.discharge.bias","retina.discharge.weight","retina.directions"}
    combined=dict(d)
    transferred=0
    for key in p:
        if key.startswith("retina.discharge."):
            assert same(d[key][1:],p[key][1:]),key
            combined[key]=torch.cat((p[key][:1],d[key][1:]),0)
            transferred+=p[key][0].numel()
        else:
            assert same(d[key],p[key]),key
        if key in h:
            assert same(d[key],h[key]),key
    combined["threshold"]=h["threshold"]
    return combined,dict(identical_all=len(set(h)&set(p)),identical_pen_permission=len(p)-2,
            permission_row=transferred,threshold=h["threshold"].numel(),
            tip=d["tip.weight"].numel()+d["tip.bias"].numel(),pole=d["pole"].numel())


@torch.no_grad()
def attach(a):
    src=ck.source()
    records={}
    for role,item in (("direction",a.checkpoint),("permission",a.permission),("hand",a.hand)):
        model,data=assembly.load(item,"cpu")
        for name in ("core","actuator","contract","sensor","pulse","joined","shared_peak","coincidence",
                     "paper_window","page","key_phase","word_power","turn","weave","inhibit","barrier",
                     "tile_margin","pen","bearing","rise","residual","word_contact"):
            key=name+".py"
            if key in data["sources"]:
                assert data["sources"][key]==src[key],key
        assert data["step"]==250
        records[role]=(model,data)
    net,d=records["direction"]
    veto,p=records["permission"]
    hand,h=records["hand"]
    assert type(hand) is Rise and type(veto) is Barrier
    assert p["traces"]["projection"]=="cover" and p["traces"]["info"]["specific"]
    if type(net) is Pen and d["traces"].get("calibration")=="layer4":
        cls,stage=Linked,"rehearse_linked"
    elif type(net) is Bearing:
        cls,stage=Axis,"rehearse_axis"
    else:
        raise ValueError("Expected orthogonal or optical direction")
    seed=net.core.seed
    cfg=replace(io.Config(**d["config"]),stage=stage)
    combined,audit=parents(net,veto,hand)
    target=cls(seed).eval()
    target.load_state_dict(combined,strict=True)
    target.core.refresh()
    assert same(target.spelling_signs,veto.spelling_signs)
    assert same(target.spelling_active,veto.spelling_active)
    assert sum(m is target.core for m in target.modules())==1
    for key,val in target.state_dict().items():
        assert same(val,combined[key]),key
    refs=dict(direction=a.checkpoint,permission=a.permission,hand=a.hand)
    hashes={k:fp(item) for k,item in refs.items()}
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    metadata=dict(parents=refs,digests=hashes,audit=audit,stage=stage,seed=seed,
       installed_from="direction",updates=0,device="cpu",usd=0,os_input=False)
    ck.record(folder/"settings.json",dict(**metadata,at=now(),sources=src))
    doc=dict(d,model=target.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=src,
         optimizer={},scheduler={},traces=metadata)
    assert ck.position(cfg,doc["step"])==doc["stream_position"]
    pt=write(folder,"u000250",doc)
    restored,after=assembly.load(pt,"cpu")
    assert type(restored) is cls
    for key,val in restored.state_dict().items():
        assert same(val,combined[key]),key
    for k in ("ctx","scene","stream_position","random"):
        assert ck.differences(after[k],d[k])==0.,k
    dims=target.dimensions(target.initial(1))
    ck.record(folder/"calibration.json",dict(seed=seed,stage=stage,step=250,inherited=True,
        checkpoint=pt,parent=a.checkpoint,verified=True,updates=0,parents=refs,digests=hashes,
        common_tensors=audit["identical_all"],audit=audit,
        fit=dict(learned=0,transferred=audit["permission_row"]+audit["threshold"],
        active="One CFB with optical margin, rivalry, learned onset, inhibition, colour and heading"),
        dimensions=dims,sources=src,at=now(),usd=0))
    print(pt,audit,dims["additions"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--permission",required=True)
    cli.add_argument("--hand",required=True)
    cli.add_argument("--name",required=True)
    # Use the same module identity for the constructor and loader.
    from linked import attach as run
    run(cli.parse_args())
