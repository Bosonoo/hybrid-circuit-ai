"""Recreate the practice-only solve and measure the single changed tensor."""
import argparse
from dataclasses import replace,asdict
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from contract import Config
from distinguish import Distinguish
from fit_mature import parent_check
from join_union import neutral
from paper_window import Pad
from related import Related
from verb_transfer import fit
from trainer import now
from visit_full import write,fp


@torch.no_grad()
def build(a):
    before=parent_check(a.checkpoint,"distinguish.json")
    study=json.loads((ck.private(a.fit)/"shared.json").read_bytes())
    assert before["verified"] and before["sha256"]==study["source"]
    parent,d=assembly.load(a.checkpoint,"cpu")
    assert type(parent) is Distinguish and before["seed"]==study["seed"]==parent.core.seed
    adapted,_,info=fit(parent,Pad("cpu"),parent.core.seed)
    digest=hashlib.sha256(adapted.contiguous().numpy().tobytes()).hexdigest()
    assert study["digest"]==digest and json.loads(json.dumps(info))==study["info"]
    cfg=replace(Config(**d["config"]),stage="rehearse_related")
    dest=ck.private(a.name)
    dest.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(seed=cfg.seed,stage=cfg.stage,fit=a.fit,checkpoint_parent=a.checkpoint,
          source=before["sha256"],steps=0,svd=2,device="cpu",os_input=False,usd=0)
    ck.record(dest/"settings.json",dict(**meta,sources=src,config=asdict(cfg),at=now()))
    net=assembly.architecture(cfg.stage)(cfg.seed).eval()
    assert type(net) is Related
    net.load_state_dict(dict(d["model"],tool_words=adapted),strict=True)
    net.core.refresh()
    start=net.initial(2)
    obs=neutral(start)
    original=parent.tick(obs,parent.initial(2))
    gap=ck.differences(net.tick(obs,start),original)
    assert gap==0.
    pt=write(dest,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                              sources=src,assembly=meta))
    after,stored=assembly.load(pt,"cpu")
    changed=[k for k,v in d["model"].items() if not torch.equal(v,stored["model"][k])]
    assert changed==["tool_words"]
    assert torch.equal(adapted,stored["model"]["tool_words"])
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==before["dimensions"]["state"]
    assert dims["additions"]==before["dimensions"]["additions"]+80
    ck.record(dest/"related.json",dict(**meta,checkpoint=pt,verified=True,neutral=gap,dimensions=dims,
              sha256=fp(pt),same=len(d["model"])-1,changed=changed,digest=digest))
    print(pt,gap,changed,dims["additions"],sum(dims["state"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--fit",required=True)
    build(p.parse_args())
