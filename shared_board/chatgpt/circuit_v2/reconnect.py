"""Restore the page strobe once on the final core, without changing a weight."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import accord_exam as ae
import assembly
import checkpoint as ck
from contract import Config
from core import VOCAB
from fit_mature import parent_check
from folio import Folio
from folio_origin import restored
from join_union import neutral
import release
import strobes
from trail_memory import LineTrail
from trainer import now
from visit_full import write,fp


def count(core):
    return sum(h is strobes.route for h in core._forward_pre_hooks.values())


class Reconnect:
    def __init__(self,seed):
        super().__init__(seed)
        if count(self.core):
            raise RuntimeError("The replacement already carries its own switch")
        strobes.isolate(self)


class Reline(Reconnect,LineTrail):
    pass


class Relink(Reconnect,Folio):
    pass


CHOICES={"reline":Reline,"relink":Relink}
PARENTS={"trailline":("reline",LineTrail),"folio":("relink",Folio)}


def mixed(old,new,seed):
    """Inspect non-zero input packets, including quiet rows in the same batch."""
    assert count(old)==0 and count(new)==1
    g=torch.Generator().manual_seed(22990121+seed)
    eye=torch.randn((4,6,160),generator=g)
    words=F.one_hot(torch.randint(VOCAB,(4,6),generator=g),VOCAB).float()
    on=torch.tensor([[0]*6,[1]*6,[0,1,1,0,1,0],[1,0,0,1,0,1]],dtype=torch.bool)
    asserted=torch.where(on[:,:,None],0.,eye)
    ref=old(asserted,old.initial(4),words,on)
    before=old(eye,old.initial(4),words,on)
    actual=new(eye,new.initial(4),words,on)
    neutral=ck.differences(old(eye,old.initial(4)),new(eye,new.initial(4)))
    gap=ck.differences(ref,actual)
    effect=ck.differences(before,actual)
    assert gap==neutral==0. and effect>0.
    return dict(masked=gap,unchanged=neutral,effect=effect,active=int(on.sum()),total=on.numel())


@torch.no_grad()
def run(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    base,state=assembly.load(o.checkpoint,"cpu")
    parent=state["config"]["stage"].removeprefix("rehearse_")
    k,cls=PARENTS[parent]
    assert type(base) is cls
    prior=parent_check(o.checkpoint,parent+".json")
    seed=base.core.seed
    assert prior["seed"]==seed
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    cfg=replace(Config(**state["config"]),stage="rehearse_"+k)
    info=dict(stage=cfg.stage,checkpoint_parent=o.checkpoint,source=prior["sha256"],seed=seed,
              parent_method=parent,device="cpu",os_input=False,usd=0.,updates=0,added=0,
              thresholds=prior.get("thresholds",False))
    ck.record(folder/"settings.json",dict(**info,at=now(),sources=src))
    path=write(folder,"u001000",dict(state,config=asdict(cfg),stamp=cfg.stamp(),assembly=info,sources=src))
    net,copy=assembly.load(path,"cpu")
    assert type(net) is assembly.architecture(cfg.stage) and copy["assembly"]==info
    weights=ck.differences(net.state_dict(),base.state_dict())
    initial=ck.differences(net.initial(1),base.initial(1))
    assert weights==initial==0.
    dim=net.dimensions(net.initial(1))
    assert dim==base.dimensions(base.initial(1))
    before,after=base.initial(2),net.initial(2)
    gaps=[]
    for _ in range(2):
        obs=neutral(before)
        x,before,a=base.tick(obs,before)
        y,after,b=net.tick(obs,after)
        gaps.append(ck.differences((x,before,a),(y,after,b)))
    assert max(gaps)==0.
    control=mixed(base.core,net.core,seed)
    record=dict(**info,checkpoint=path,sha256=fp(path),verified=True,weight_gap=weights,initial_gap=initial,
         neutral=gaps,route=count(net.core),mixed=control,dimensions=dim)
    assert restored(record,parent_check)==prior
    rows=ae.fixtures(net,seed,o.checkpoint)
    ck.record(folder/"fixture.json",rows)
    ck.record(folder/(k+".json"),record)
    ck.record(folder/"complete.json",dict(checkpoint=path,tests=len(rows)))
    print(seed,k,control,"legacy",sum(v["said"]==v["wanted"] for v in rows),
          "lost",sum(v["loss"] for v in rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
