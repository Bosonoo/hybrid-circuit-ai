"""Combine measured contacts from compatible same-seed checkpoints.

Do not average checkpoints or call either parent as a second policy.
The only learned tensor carried across from the hand is two coefficients.
"""
from dataclasses import replace,asdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import checkpoint as ck
from coincidence import CoincidentEye
import contract as io
from rise import Onset,Rise
from tile_margin import MarginContact
from trainer import now
from visit_full import write
from word_power import Evidence,EvidenceEye,revise


class Detail(MarginContact,Evidence):
    pass


class SettledWordEye(EvidenceEye,CoincidentEye):
    # WordEye separates its additional trace before the 75-value
    # paired sampler. Both transitions then use identical cue continuity.
    pass


class Still(Onset,Detail):
    def __init__(self,seed):
        super().__init__(seed)
        self.retina=SettledWordEye()


def compare(power,hand):
    assert power.core.seed==hand.core.seed
    common=set(power.state_dict())&set(hand.state_dict())
    missing=set(hand.state_dict())-common
    extra=set(power.state_dict())-common
    assert missing=={"threshold"},missing
    assert extra=={"phase_gain","retina.discharge.bias","retina.discharge.weight","retina.directions"},extra
    a,b=power.state_dict(),hand.state_dict()
    for key in common:
        assert torch.equal(a[key],b[key]),key
    return len(common)


def attach(checkpoint,hand,name):
    base,d=assembly.load(checkpoint,"cpu")
    learned,h=assembly.load(hand,"cpu")
    assert type(base) is assembly.architecture("rehearse_detail") and type(learned) is Rise
    common=compare(base,learned)
    seed=base.core.seed
    model=Still(seed)
    combined={**base.state_dict(),"threshold":learned.threshold.detach().clone()}
    model.load_state_dict(combined,strict=True)
    model.core.refresh()
    cfg=replace(io.Config(**d["config"]),stage="rehearse_still")
    folder=ck.private(name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    doc=dict(d,stamp=cfg.stamp(),config=asdict(cfg),sources=src,model=model.state_dict(),
        traces=dict(parent=checkpoint,hand=hand,common_tensors=common,parent_traces=d["traces"],
                added=["threshold"],hand_step=h["step"]))
    assert ck.position(cfg,doc["step"])==doc["stream_position"]
    ref=write(folder,f'u{doc["step"]:06}',doc)
    restored,after=assembly.load(ref,"cpu")
    assert ck.differences(restored.state_dict(),combined)==0
    for key in ("ctx","scene","scheduler","optimizer","random","stream_position"):
        assert ck.differences(after[key],d[key])==0,key
    ck.record(folder/"calibration.json",dict(seed=seed,stage=cfg.stage,step=d["step"],checkpoint=ref,
           parent=checkpoint,hand=hand,common_tensors=common,updates=0,verified=True,
           fit=dict(learned=0,transferred=2,active="Optical margin, competition and pressure onset"),
           sources=src,dimensions=model.dimensions(model.initial(1)),at=now(),usd=0))
    print(ref,common,"identical tensors, two transferred coefficients",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--hand")
    a=cli.parse_args()
    if a.hand:
        attach(a.checkpoint,a.hand,a.name)
    else:
        revise(a.checkpoint,a.name,cls=Detail,parent=Evidence,stage="rehearse_detail",
               description="Use the measured optical margin on the printed action checkpoint")
