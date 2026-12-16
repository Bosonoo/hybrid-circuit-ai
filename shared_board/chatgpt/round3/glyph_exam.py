"""R3GLYPH. Free event trajectories and isolated counterfactuals."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_fit import OUT,check,source,fit,checksum,CODE,TAGS
from glyph_world import SALTS,PANELS,N,PHASES,panel,package,digest
from glyph_cell import SOUND,OCC,TILE,canvas

FIRST=5
LAST=10


def record(out):
    heard=out.sound.view(-1,14,54)
    label=torch.where(heard.amax(2)>.5,heard.argmax(2),-1)
    point=torch.where(out.point.amax(1)>.5,out.point.argmax(1),-1)
    active=torch.stack([out.passive,out.unknown,point,out.paint,out.update,
                  out.mode.argmax(1),out.row.argmax(1)],1)
    checks=active.round().long().tolist()
    words=label.tolist()
    wet=canvas(out.field).flatten(1)>.5
    cells=[[] for _ in checks]
    for i,j in torch.nonzero(wet).tolist():
        cells[i].append(j)
    return [[*a,b,c] for a,b,c in zip(checks,words,cells,strict=True)]


@torch.inference_mode()
def simulate(net,batch,dev):
    # These are the only two sensory inputs.
    words=batch.ids.to(dev)
    images=batch.rgb.to(dev)
    n=len(words)
    assert n==2*N
    saved=None
    traces={}
    for condition in ("normal","cross","erase","blind"):
        original=condition in ("normal","blind")
        if original:
            state=net.start(n)
            begin=0
        else:
            state=saved.clone()
            begin=FIRST
            if condition=="cross":
                q=state[:,:,SOUND:OCC]
                q.copy_(q.roll(N,0))
                assert torch.equal(state[:,:,:SOUND],saved[:,:,:SOUND])
            else:
                state[:,:,:SOUND]=0.
        rows=[]
        for j in range(begin,len(PHASES) if condition=="normal" else LAST):
            if j==FIRST and condition=="normal":
                saved=state.clone()
            rgb=images[:,j]
            if condition=="blind" and j<3:
                rgb=rgb.clone()
                rgb[:,0]=0.
            state,result=net(state,words[:,j],rgb,sharp=True)
            assert torch.isfinite(state).all() and state.min()>=0 and state.max()<=1
            rows.append(record(result))
        traces[condition]=rows
    return dict(proof=digest(*batch),outcomes=traces)


def evaluate(tag,net,dev):
    cases={}
    start=int(time.time())
    for salt in SALTS:
        for style in PANELS:
            held=package(*panel(salt,style),dim=style=="dim")
            cases[f"{salt}_{style}"]=simulate(net,held,dev)
        print(tag,salt,len(cases),flush=True)
    result=dict(tag=tag,model=checksum(net),trials=cases,started=start,ended=int(time.time()))
    path=OUT/CODE/(tag+"_test.json")
    path.write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n",
                    encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    q=cli.parse_args()
    torch.set_num_threads(1)
    check(q.device)
    seed=None
    examples=None
    for tag in q.jobs:
        if seed!=int(tag[-1]):
            seed=int(tag[-1])
            examples=source(seed,q.device)
        fitted=fit(tag,q.device,examples)
        evaluate(tag,fitted,q.device)
