"""V2APERTURE2 and V2UNSHADE. No deployment code uses the practice deck."""
from pathlib import Path
import argparse
from dataclasses import asdict,replace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
import contract as io
from keyworld import Deck
from linked import Axis
from page_fit import marks
from trainer import now
from unshade import Unshade,sight,restore,CLASSES,WIDTH,FACES,LIMIT,GAP
from visit_full import write,fp


def masks(spots):
    # Cursor centre at x=-1..8 and y=-1..16 relative to the glyph's
    # top-left pixel. Every such case overlaps, in addition to clear.
    y,x=torch.meshgrid(torch.arange(-1,17),torch.arange(-1,9),indexing="ij")
    offset=torch.stack((x-4,y-8),-1).reshape(-1,1,2).float()
    visible=(spots-offset).abs().amax(-1)>1.
    assert not visible.all(-1).any()
    return torch.cat((visible,torch.ones(1,WIDTH,dtype=torch.bool)),0)


def optical(net,light):
    truth=torch.arange(CLASSES)[None,:]
    visible=masks(net.spots)
    valid=visible[:,None,:].expand(-1,CLASSES,-1).flatten(0,1)
    data=[]
    for j,face in enumerate(light):
        sampled=face[None,:,:].expand(len(visible),-1,-1).flatten(0,1)
        # The known pointer is suppressed before normalising.
        bare=sight(sampled)
        hidden=bare*valid
        hidden=hidden/hidden.amax(1,keepdim=True).clamp_min(.025)
        value,used,margin,agreement,guess=restore(hidden,valid,net.patterns)
        original=net.read(hidden).argmax(1).reshape(-1,CLASSES)
        new=net.read(torch.where(used,value,hidden)).argmax(1).reshape(-1,CLASSES)
        assert torch.equal(original[-1],new[-1])
        r=original[:-1]==truth
        q=new[:-1]==truth
        tied=(agreement>LIMIT)&(margin<=GAP)&~valid.all(1,keepdim=True)
        used=used.reshape(-1,CLASSES)[:-1]
        row=dict(face=j,practice=j<FACES,n=r.numel(),positions=len(visible)-1,all_clear=CLASSES,
               clean_hits=int((original[-1]==truth).sum()),prior=int(r.sum()),updated=int(q.sum()),
               enabled=int(used.sum()),rescued=int((q&~r).sum()),lost=int((r&~q).sum()),
               bad_completion=int((used&~q).sum()),ties=int(tied.sum()),
               failures_per_symbol=(~q).sum(0).tolist())
        data.append(row)
        print(j,row["prior"],row["updated"],row["lost"],row["ties"],flush=True)
    return data


@torch.no_grad()
def main(a):
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Axis
    fresh=ck.source()
    for k in ("linked","page","shade","page_fit","tile_margin","tile_eye","keyworld","paper_window"):
        assert d["sources"][k+".py"]==fresh[k+".py"]
    net=Unshade(parent.core.seed).eval()
    err=net.load_state_dict(parent.state_dict(),strict=False)
    assert not err.unexpected_keys and err.missing_keys==["patterns"]
    net.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_unshade")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(seed=cfg.seed,checkpoint=a.checkpoint,source=fp(a.checkpoint),
        sources=fresh,device="cpu",at=now(),faces=[0,1],limit=LIMIT,gap=GAP,
        lesson="same 132 aligned optical symbols",os_input=False,usd=0))
    deck=Deck("cpu")
    light=marks(deck).flatten(2)
    net.patterns.copy_(sight(light[:FACES].flatten(0,1)).reshape(FACES,CLASSES,WIDTH))
    assert (net.patterns>=0.).all() and (net.patterns<=1.).all()
    assert net.patterns.numel()==16896
    assert torch.equal(net.patterns.mean(0)[:-1].T,net.articulate.weight)
    for name,value in parent.state_dict().items():
        assert torch.equal(value,net.state_dict()[name]),name
    # Install the training-face projections before evaluating any other face.
    doc=dict(d,model=net.state_dict(),config=asdict(cfg),stamp=cfg.stamp(),sources=fresh,
        optimizer={},scheduler={},traces=dict(parent=a.checkpoint,digest=fp(a.checkpoint),updates=0,
        practice=FACES*CLASSES,role="supervised appearance weights",faces=[0,1]))
    pt=write(folder,"u000250",doc)
    rebuilt,copy=assembly.load(pt,"cpu")
    assert ck.differences(rebuilt.state_dict(),net.state_dict())==0
    for k in ("ctx","scene","random","stream_position"):
        assert ck.differences(copy[k],d[k])==0.,k
    scores=optical(rebuilt,light)
    ck.record(folder/"optical.json",dict(seed=cfg.seed,diagnostic=True,rows=scores))
    ck.record(folder/"calibration.json",dict(seed=cfg.seed,checkpoint=pt,parent=a.checkpoint,
            step=250,inherited=True,verified=True,updates=0,stage=cfg.stage,at=now(),
            dimensions=net.dimensions(net.initial(1)),sources=fresh,usd=0,fit=dict(
            active="masked light restoration",learned=net.patterns.numel(),extra_labels=0)))
    print(pt,net.patterns.numel(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    main(cli.parse_args())
