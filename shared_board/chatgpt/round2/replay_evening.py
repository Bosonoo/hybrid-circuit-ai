"""PVR. Reproduce seven written PW1R records first, retaining every original."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_restart import (Codec,restart_cases,WORK,save_json,padded,checked,speak,
                           state_hash,source_id,pack,save_live,load_live,archive,digest)
from pulse_local_exam import NAMES,TAG,STEPS,setup
from pulse_local import make
from lessons import load_json


def evening(names=NAMES,tag=TAG,factory=make,steps=STEPS):
    c = Codec()
    r = restart_cases(c)
    # The second process can read only the new prompts and live snapshot.
    tail = [row[1] for row in r]
    path = WORK/f"{tag}_after.json"
    if path.exists():
        assert tail==load_json(path)
    else:
        save_json(path,tail)
    first = padded(c,[row[0] for row in r])
    second = padded(c,tail)
    for n in names:
        net,_,m = checked(n,c,"cuda",tag,factory,steps)
        net.cpu()
        assert digest(net.state_dict())==m["model_hash"]
        one,s = speak(net,c,first)
        two,end = speak(net,c,second,s)
        before = state_hash(s)
        # A full-length unbroken run, without column padding in between.
        whole = padded(c,[a+b for a,b,_ in r])
        same,v = speak(net,c,whole)
        serial = []
        i,j = 0,0
        for a,b,_ in r:
            serial.extend(one[i:i+len(a)])
            serial.extend(two[j:j+len(b)])
            i,j = i+len(a),j+len(b)
        assert serial==same and state_hash(v)==state_hash(end)
        # Check that an evening without the later prompts yields the same state.
        old,state = speak(net,c,first)
        assert old==one and state_hash(state)==before
        record = dict(before=before,end=state_hash(end),
                  model=m["model_hash"],inputs=source_id(repr(r).encode()),
                  first=pack(one),second=pack(two),whole=pack(same))
        dest = WORK/f"{tag}_{n}_evening.json"
        saved = archive(tag,n)
        if dest.exists():
            assert record==load_json(dest)
            name,previous,table,prior = load_live(saved,factory)
            assert n==name and c.lex==table.lex and state_hash(prior)==before
            assert digest(previous.state_dict())==m["model_hash"]
            print(n,"existing record and snapshot verified",flush=True)
        else:
            save_json(dest,record,compact=True)
            save_live(saved,n,net,c,state)
            print(n,"saved and independent uninterrupted run recorded",flush=True)


if __name__=="__main__":
    setup()
    evening()
