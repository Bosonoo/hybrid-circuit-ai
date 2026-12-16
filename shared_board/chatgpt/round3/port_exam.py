"""R3PORT. Dialogue, corrections, changes of name, interrupted travel and ink."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from port_cell import Companion,CODE,SALTS,TAGS,CHARGE,PATTERN,INK
from port_world import Visit,KINDS,STYLES,PAIRS,N,laws
from way_exam import OUT,save,say,capture,rewind,drive
from glyph_words import digest


def hear(s,q,rgb=None):
    item=say(s,q,rgb)
    # Preserve actual speech, gesture and place without copying the input prompt.
    fields=("words","cap","start","actions","finish","active","target","drawing","update")
    record={u:item[u] for u in fields}
    record["pending"]=s.state[PATTERN].amax(1).gt(.5).tolist()
    return record


def encounter(s,w,style,law):
    before=s.state[CHARGE]
    if law=="exchange":
        before.copy_(before.roll(PAIRS,0))
    if law=="cut":
        before.fill_(.5)
    before=before.clone()
    probe=digest(before,s.state[INK])
    plan="gate" if style=="fresh" else style
    frames=tuple(tuple(v.to(s.dev) for v in pair) for pair in w.frames(plan))
    ask,request,draw=w.prompt[style][-3:]
    spoken=hear(s,ask)
    point=hear(s,request,frames[0][0])
    trip=drive(s,w,plan,"live" if law=="live" else "exchange",frames)
    drawing=hear(s,draw)
    return dict(phase=probe,heard=spoken,point=point,film=trip,ink=drawing,
                retained=torch.equal(s.state[CHARGE],before))


@torch.inference_mode()
def examine(s,w):
    s.begin()
    lesson=[hear(s,x,w.begin[:,i].to(s.dev)) for i,x in enumerate(w.study)]
    introduction=capture(s)
    trials={}
    for description in ("gate","fresh"):
        rewind(s,introduction)
        log=[]
        for step,q in zip(KINDS[:-3],w.prompt[description][:-3],strict=True):
            screen=w.rename.to(s.dev) if step=="renamed" else None
            log.append(hear(s,q,screen))
        # No text, frame, cursor trail or query survives this restore.
        saved=s.dump()
        s.clear()
        s.restore(saved)
        assert saved==s.dump()
        snap=capture(s)
        for style in (("gate","trade") if description=="gate" else ("fresh",)):
            assert w.prompt[description][:-3]==w.prompt[style][:-3]
            panel={}
            for law in laws(style):
                rewind(s,snap)
                panel[law]=encounter(s,w,style,law)
            trials[style]=dict(messages=log,checks=panel,length=len(saved))
            print(s.tag,w.salt,style,flush=True)
    return dict(proof=w.stamp,study=lesson,styles=trials)


def run(tag,dev,make=Companion,code=CODE,salts=SALTS,design=Visit):
    begin=int(time.time())
    s=make(tag,N,dev)
    panels={str(k):examine(s,design(k)) for k in salts}
    doc=dict(tag=tag,models=s.parts,started=begin,ended=int(time.time()),panels=panels)
    save(OUT/code/(tag+"_test.json"),doc)
    print(tag,doc["ended"]-begin,"seconds",flush=True)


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
