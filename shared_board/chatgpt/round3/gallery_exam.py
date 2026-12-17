"""R3GALLERY. Single-stream runs through the actual interaction code."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gallery_core import (Session,trained,TAGS,STATE,STILL,ASK,TOP,COAST,LOOKS,START,CODE,
                          fingerprint,numeric,checksum)
from find_cell import store,OUT
from nearby_world import make_case,gallery,ordered,axis

NUMBERS=tuple(range(12))
VIEWS=("mixed","extra")


def finish(s):
    r=s.audit()
    return dict(answer=s.answer,chosen=s.chosen,grade=r,key=s.key(),hand=s.hand[0].tolist(),
                motion=s.speeds,trail=s.trail)


def play(s):
    key=fingerprint(numeric(s.before))
    source=fingerprint((s.screen,))
    s.run()
    assert len(s.path)==LOOKS
    choices=s.possibilities()
    r=dict(turn=s.turn,mode=s.net.optics,theme=s.theme,source=source,reset=key,looks=s.path,choices=choices,
           initial=s.initial,guess=s.replies.tolist(),changes=s.changed)
    if s.stage=="question":
        assert len(choices)==2 and s.initial==ASK and not s.speeds
        boundary=s.key()
        seq=[]
        for word in (*choices,choices[0]):
            assert s.key()==boundary
            s.respond(word)
            s.run()
            seq.append(finish(s))
            s.rewind()
        assert seq[0]==seq[2] and s.key()==boundary
        r.update(pre=boundary,outcomes=seq[:2],replay=seq[2]["key"])
    else:
        assert not choices
        r.update(pre="",outcomes=[finish(s)],replay="")
    assert fingerprint(numeric(s.before))==key
    return r


@torch.inference_mode()
def run(tag):
    begin=int(time.time())
    net=trained(tag)
    parent=checksum(net)
    s=Session(net,0,"mixed",0,False)
    visits=[]
    for number in NUMBERS:
        for keep in (False,True):
            views=[]
            for theme in VIEWS:
                for turn in range(3):
                    for mode in ("all","old"):
                        net.optics=mode
                        s.start(number,theme,turn,keep,0)
                        views.append(play(s))
                    for field in ("source","reset","looks","guess","changes"):
                        assert views[-1][field]==views[-2][field]
            assert len({x["reset"] for x in views})==1
            visits.append(dict(number=number,keep=keep,views=views,command=s.command,
                              question=s.question,word=s.word))
        for a,b in zip(visits[-2]["views"],visits[-1]["views"],strict=True):
            assert a["source"]==b["source"]
        print(tag,number,int(time.time())-begin,flush=True)
    net.optics='all'
    assert parent==checksum(net)
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,started=begin,ended=int(time.time()),
                    parent=parent,visits=visits,bytes=sum(q[0].numel()*q.element_size() for q in numeric(s.live))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    torch.set_num_threads(1)
    for tag in p.parse_args().jobs:
        run(tag)
