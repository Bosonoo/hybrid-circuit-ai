"""PW1. Read ordinary streams, then change only how a message is probed."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pulse_world import PROBES,NAMES,STEPS,TAG,make,setup
from world_exam import (clock,checked,Text,read,BENCH,Codec,WORK,save_json,run,
                        answer,digest,pack)


def effects(net,c,book,device):
    x = book.inputs.to(device)
    i,j = book.at.to(device)
    out = {}
    assert not net.probe
    try:
        for key in PROBES:
            net.probe = key
            seq,s = run(net,x)
            y = [answer(c,v) for v in seq[i,j].tolist()]
            out[key] = dict(answers=pack(y),counts=book.first_right(y),end=digest(s._asdict())[:32])
    finally:
        net.probe = ""
    return out


def exam(names,device,tag=TAG,factory=make,steps=STEPS,more=None):
    c = Codec()
    books = {k:Text(c,k) for k in BENCH}
    if more:
        assert not set(books)&set(more)
        books.update(more)
    for n in names:
        print(clock(),tag,n,"checking",flush=True)
        net,carry,m = checked(n,c,device,tag,factory,steps)
        scores,change = {},{}
        for k,b in books.items():
            row = read(net,c,b,carry,device)
            full = row["modes"]["full"]
            scores[k] = row
            if len(b.modes)>1:
                y = effects(net,c,b,device)
                assert all(z["end"]==full["end"] for z in y.values())
                if not net.live:
                    assert full==row["modes"]["links"] and row["modes"]["cells"]==row["modes"]["both"]
                change[k] = y
            print(clock(),tag,n,k,"scored",flush=True)
        save_json(WORK/f"{tag}_{n}_result.json",dict(model=m,scores=scores,change=change),compact=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=("evening","morning","exam"))
    p.add_argument("names",nargs="+",choices=NAMES)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a = p.parse_args()
    setup()
    if a.mode=="evening":
        from world_restart import evening
        evening(a.names,TAG,make,STEPS)
    elif a.mode=="morning":
        from world_restart import morning
        morning(a.names,TAG,make)
    else:
        exam(a.names,a.device)
