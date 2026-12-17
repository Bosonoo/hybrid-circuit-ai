"""R3STAMPR. Plain use, refusal and word-order controls on an identical memory."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from consent_cell import Companion,contacts,checksum,CODE
from consent_world import SALTS,Check,TEST,GUARDS,LAWS,code
from stamp_exam import (emit,proof,reload_state,capture,rewind,examine,main,EVENTS,LESSON)
from stamp_cell import WAIT


@torch.inference_mode()
def assess(s,w):
    d=examine(s,w)
    s.begin()
    for i,x in enumerate(w.study):
        emit(s,x,w.begin[:,i])
    for e in EVENTS[:5]:
        emit(s,*w.stream[e])
    reload_state(s)
    assert d["checks"]["live"]["at"]==proof(s)
    snap=capture(s)
    engine=s.model.plate.effects
    data,doc=contacts(s.tag)
    assert checksum(engine)==doc["model"]
    card=w.stream["apply1"][1]
    probes={}
    for k,q in w.tests.items():
        rewind(s,snap)
        # On the same stored lesson, compare only the edit drive. Only
        # the main method goes through the real speech and readback.
        mem=(s.state[LESSON]-.5)*2.
        item=engine.describe(code(q).to(s.dev)[:,None],card[:,None,2:,:8,:8].flatten(-2).to(s.dev))
        guess={}
        for law in LAWS:
            alt=data[law].to(s.dev) if law in ("flat","shuffle") else None
            answer=engine.decide(item,mem,law,alt)
            guess[law]=(answer.logits[:,0].argmax(-1)+WAIT).tolist()
        first=emit(s,q,card)
        later=emit(s,*w.stream["read1"])
        assert guess["full"]==first["command"]
        if k in GUARDS:
            assert d["guards"][k]==dict(first=first,read=later)
        if k=="request":
            assert first==d["checks"]["live"]["events"]["apply1"]
        probes[k]=dict(first=first,later=later,actions=guess)
    d["probes"]=probes
    assert checksum(engine)==doc["model"]
    return d


if __name__=="__main__":
    main(make=Companion,code=CODE,salts=SALTS,design=Check,examination=assess)
