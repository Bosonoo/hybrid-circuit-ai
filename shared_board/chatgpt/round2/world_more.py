"""DW1R. Repeat original readers, test extra readers and interrupt the direction wire."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,save_json
from world_exam import (Codec,NAMES,checked,setup,run,read,exam,clock,pack,answer,digest)
from world_text import Text
from world_fit import make as previous
from world_revision import make,TAG,STEPS

OLD = "DW1"
NEW = dict(short=7600,long=7601)
CUTS = ("rotate","uniform")


def altered(net,c,book,device):
    x = book.inputs.to(device)
    i,j = book.at.to(device)
    measurements = {}
    assert not net.condition
    try:
        for cut in CUTS:
            net.condition = cut
            seq,s = run(net,x)
            out = [answer(c,v) for v in seq[i,j].tolist()]
            measurements[cut] = dict(answers=pack(out),end=digest(s._asdict())[:32])
    finally:
        net.condition = ""
    return dict(stream=book.summary(),modes=measurements)


def readers(names,device,prior):
    tag = OLD if prior else TAG
    c = Codec()
    extra = {k:Text(c,k,seed=i) for k,i in NEW.items()}
    old = {} if prior else {k:Text(c,k) for k in ("short","fresh")}
    for n in names:
        net,carry,m = checked(n,c,device,tag,previous if prior else make,STEPS)
        scores = {k:read(net,c,v,carry,device) for k,v in extra.items()}
        print(clock(),tag,n,"new scores recorded",flush=True)
        changed = {} if prior else {k:altered(net,c,q,device) for k,q in
                                    [*old.items(),("repeat",extra["short"])]}
        save_json(WORK/f"{tag}_{n}_later.json",dict(model=m,scores=scores,changed=changed),compact=True)
        print(clock(),tag,n,"repeats recorded",flush=True)


if __name__=="__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage",choices=("evening","morning","same","earlier","extra"))
    a.add_argument("names",nargs="+",choices=NAMES)
    a.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    x = a.parse_args()
    setup()
    if x.stage=="evening":
        from world_restart import evening
        evening(x.names,TAG,make,STEPS)
    elif x.stage=="morning":
        from world_restart import morning
        morning(x.names,TAG,make)
    elif x.stage=="same":
        exam(x.names,x.device,TAG,make,STEPS)
    else:
        readers(x.names,x.device,x.stage=="earlier")
