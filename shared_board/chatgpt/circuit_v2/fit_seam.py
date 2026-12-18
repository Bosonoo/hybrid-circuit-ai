"""Change one physical coupling without any fit, revision of thresholds or state surgery."""
import argparse
from dataclasses import replace,asdict
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
from arrive import confidence,offset
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from join_union import neutral
from seam import Seam,Hinge,Dock
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    old,d=assembly.load(a.checkpoint,"cpu")
    seed=old.core.seed
    parent=d["config"]["stage"].removeprefix("rehearse_")
    tag={"compare":"seam","open":"hinge","dial":"dock"}[parent]
    info=parent_check(a.checkpoint,parent+".json")
    assert info["verified"] and seed==info["seed"]
    cfg=replace(Config(**d["config"]),stage="rehearse_"+tag)
    src=ck.source()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=info["sha256"],
         steps=0,device="cpu",os_input=False,usd=0.,change="pressure uses current recovery target")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    net=assembly.architecture(cfg.stage)(seed).eval()
    net.load_state_dict(d["model"],strict=True)
    net.core.refresh()
    st=net.initial(4)
    obs=neutral(st)
    base=old.tick(obs,old.initial(4))
    neutral_gap=ck.differences(net.tick(obs,st),base)
    assert neutral_gap==0.
    # Test the two required conditions independently in the same batch.
    # No synthetic state ever enters a saved model or a scored visit.
    s=st.stitch.clone()
    s[:,0]=torch.tensor([0.,0.,1.,1.])
    s[:,1]=2.
    a0=st._replace(stitch=s,pause=st.pause._replace(resumed=torch.tensor([[0.],[1.],[0.],[1.]])))
    x=old.arrival_error(a0)
    y=net.arrival_error(a0)
    assert torch.equal(x,offset(old,a0))
    assert torch.equal(x[:3],y[:3]) and torch.equal(y[3],s[3,1:3])
    assert confidence(y,net.arrival)[3,0]<.65
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                                    sources=src,assembly=meta))
    after,stored=assembly.load(pt,"cpu")
    assert type(net) is type(after) and type(after) in (Seam,Hinge,Dock)
    assert d["model"].keys()==stored["model"].keys()
    assert all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    assert ck.differences(after.tick(obs,after.initial(4)),base)==0.
    dims=after.dimensions(after.initial(1))
    for k in ("active_legacy","additions","state"):
        assert dims[k]==info["dimensions"][k]
    ck.record(folder/(tag+".json"),dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,
              dimensions=dims,neutral=neutral_gap,same=len(d["model"]),unaffected=3))
    print(pt,tag,dims["additions"],sum(dims["state"].values()),len(d["model"]),neutral_gap)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    build(p.parse_args())
