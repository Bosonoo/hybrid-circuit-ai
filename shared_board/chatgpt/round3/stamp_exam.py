"""R3STAMP. Frozen application of a demonstrated tool to a named design."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stamp_cell import Companion,TAGS,CODE,CHARGE,LESSON,INK,SALTS
from stamp_world import Lesson,N,PAIRS,EVENTS,LAWS,GUARDS,fingerprint
from port_exam import OUT,save,say,capture,rewind,PATTERN,encounter


def reload_state(s):
    saved=s.dump()
    s.clear()
    s.restore(saved)
    assert s.dump()==saved
    return len(saved)


def emit(s,lines,film=None):
    before=[s.state[j].clone() for j in (INK,CHARGE,LESSON)]
    item=say(s,lines,None if film is None else film.to(s.dev))
    fields=("words","cap","start","actions","finish","active","target","drawing","update","command")
    record={u:item[u] for u in fields}
    record["pending"]=s.state[PATTERN].amax(1).gt(.5).tolist()
    for x,j,k in zip(before,(INK,CHARGE,LESSON),("image","contacts","listener"),strict=True):
        record[k]=x.ne(s.state[j]).flatten(1).any(-1).tolist()
    return record


def proof(s):
    return dict(ink=fingerprint(s.state[INK]),plate=fingerprint(s.state[CHARGE]),
                lesson=fingerprint(s.state[LESSON]))


@torch.inference_mode()
def examine(s,w):
    s.begin()
    study=[emit(s,x,w.begin[:,i]) for i,x in enumerate(w.study)]
    start={e:emit(s,*w.stream[e]) for e in EVENTS[:5]}
    size=reload_state(s)
    snap=capture(s)
    guards={}
    for e in GUARDS:
        rewind(s,snap)
        guards[e]=dict(first=emit(s,*w.stream[e]),read=emit(s,*w.stream["read1"]))
    panel={}
    for law in LAWS:
        rewind(s,snap)
        # Only the lesson contacts are touched. The remaining state, the
        # next text and all sensor inputs are identical under intervention.
        memory=s.state[LESSON]
        if law=="exchange":
            memory.copy_(memory.roll(PAIRS,0))
        if law=="cut":
            memory.fill_(.5)
        at=proof(s)
        log={e:emit(s,*w.stream[e]) for e in EVENTS[5:]}
        assert reload_state(s)==size
        snap2=proof(s)
        tail=encounter(s,w,"gate","live")
        assert proof(s)==snap2
        panel[law]=dict(at=at,events=log,after=snap2,tail=tail)
        print(s.tag,w.salt,law,flush=True)
    return dict(world=w.proof,study=study,start=start,checks=panel,guards=guards,size=size)


def run(tag,dev,make=Companion,code=CODE,salts=SALTS,design=Lesson,examination=examine):
    t0=int(time.time())
    s=make(tag,N,dev)
    panels={str(k):examination(s,design(k)) for k in salts}
    doc=dict(tag=tag,models=s.parts,started=t0,ended=int(time.time()),panels=panels)
    save(OUT/code/(tag+"_test.json"),doc)
    print(tag,doc["ended"]-t0,"seconds",flush=True)


def main(**kwargs):
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    cli.add_argument("--device",default="cuda")
    args=cli.parse_args()
    for tag in args.jobs:
        run(tag,args.device,**kwargs)


if __name__=="__main__":
    main()
