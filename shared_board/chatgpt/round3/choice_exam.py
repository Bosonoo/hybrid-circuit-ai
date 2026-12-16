"""R3GLYPHR. An incoming token may sense the actual state before commitment."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from choice_fit import source,fit,checksum,OUT,CODE,TAGS,check
from choice_world import SALTS,STYLES,DECISIONS,N,PHASES,decision,package,panel,digest
from glyph_exam import record,simulate
from glyph_cell import SOUND,OCC

BEGIN=4
PROBES=("usual","unseen","borrowed")


@torch.inference_mode()
def choose(net,batch,dev):
    text=batch.ids.to(dev)
    rgb=batch.rgb.to(dev)
    assert len(text)==2*N
    linked=net.connected
    result={}
    memory=net.start(len(text))
    lesson=[]
    for j in range(BEGIN):
        memory,out=net(memory,text[:,j],rgb[:,j],sharp=True)
        lesson.append(record(out))
    for mode in ("normal","cut","exchange","erase"):
        net.connected=linked and mode!="cut"
        state=memory.clone()
        if mode=="exchange":
            state=state.roll(N,0)
        if mode=="erase":
            state.zero_()
        answers=[]
        for j in range(BEGIN,7):
            state,out=net(state,text[:,j],rgb[:,j],sharp=True)
            assert torch.isfinite(state).all()
            answers.append(record(out))
        result[mode]=answers
    net.connected=linked
    return dict(proof=digest(*batch),prelude=lesson,outcomes=result)


def evaluate(tag,net,dev):
    before=int(time.time())
    cases={}
    disjunction={}
    for salt in SALTS:
        for style in STYLES:
            batch=package(*panel(salt,style))
            cases[f"{salt}_{style}"]=simulate(net,batch,dev)
        for kind in PROBES:
            batch=package(*decision(salt,kind))
            disjunction[f"{salt}_{kind}"]=choose(net,batch,dev)
        print(tag,salt,len(cases),len(disjunction),flush=True)
    data=dict(tag=tag,model=checksum(net),trials=cases,choices=disjunction,
              started=before,ended=int(time.time()))
    f=OUT/CODE/(tag+"_test.json")
    f.write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n",
                 encoding="utf8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    a=cli.parse_args()
    torch.set_num_threads(1)
    check(a.device)
    for tag in a.jobs:
        examples=source(int(tag[-1]),a.device)
        model=fit(tag,a.device,examples)
        evaluate(tag,model,a.device)
        del examples,model
