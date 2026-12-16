"""R3WAYR. Same observations and travel recorder on two new decks."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_exam import (N,PAIRS,Pairs,STYLES,OUT,save,capture,rewind,say,drive,INK,SOUND,OCC)
from quiet_cell import CODE,SALTS,LocalTrip,TAGS,laws


@torch.inference_mode()
def examine(s,w):
    s.begin()
    intro=[say(s,q,w.intro[:,j].to(s.dev)) for j,q in enumerate(w.lines)]
    start=capture(s)
    trials={}
    for style in STYLES:
        pieces={}
        frames=tuple(tuple(v.to(s.dev) for v in pair) for pair in w.frames(style))
        for law in laws(style):
            rewind(s,start)
            if law=="exchange":
                v=s.state[INK][:,:,SOUND:OCC]
                v.copy_(v.roll(PAIRS,0))
                assert torch.equal(s.state[INK][:,:,:SOUND],start[INK][:,:,:SOUND])
            reply=say(s,w.request(style),frames[0][0])
            film=drive(s,w,style,law,frames)
            drawing=None
            if law in ("live","exchange") and style in ("gate","trade","wording"):
                drawing=say(s,w.draw)
            pieces[law]=dict(reply=reply,film=film,drawing=drawing)
        trials[style]=pieces
        print(s.tag,w.salt,style,flush=True)
    return dict(proof=w.stamp,setup=intro,cases=trials)


def run(tag,dev):
    begin=int(time.time())
    s=LocalTrip(tag,N,dev)
    panels={str(salt):examine(s,Pairs(salt)) for salt in SALTS}
    doc=dict(tag=tag,models=s.parts,started=begin,ended=int(time.time()),panels=panels)
    save(OUT/CODE/(tag+"_test.json"),doc)
    print(tag,doc["ended"]-begin,"seconds",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    cli.add_argument("--device",default="cuda")
    args=cli.parse_args()
    for tag in args.jobs:
        run(tag,args.device)
