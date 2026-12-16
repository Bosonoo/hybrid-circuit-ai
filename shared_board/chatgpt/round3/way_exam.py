"""R3WAY. Let the same electrical state learn, talk, walk, and operate its pen."""
import argparse
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_world import (Pairs,SALTS,STYLES,WALK,LIMIT,N,PAIRS,changed,laws,ALPHA,SIDE,
                       ARRIVE,WAIT,fingerprint)
from way_cell import CODE,TAGS,Journey,INK,SOUND,OCC,PATTERN,VOLT,Exposure
from canvas_exam import OUT,save,capture,rewind,say


def drive(s,w,style,law,frames):
    before,after=frames
    # Evaluate the two static optical inputs once. This optimization only
    # caches pure feed-forward drives, never past answers or selected paths.
    old=s.project(*before)
    later=s.project(*after)
    pos=s.position.clone()
    who=torch.arange(N,device=s.dev)
    n=who*0
    base=torch.as_tensor(w.shut if style=="sealed" else w.old,device=s.dev)
    alt=torch.as_tensor(w.new,device=s.dev) if style in ("gate","wording") else base
    live=torch.ones(N,dtype=torch.bool,device=s.dev)
    tape=[]
    proof={}
    stop=pos.clone()
    for t in range(LIMIT):
        shift=changed(style,n)
        mask=shift[:,None,None,None]
        frame=Exposure(*(torch.where(mask,b,a) for a,b in zip(old,later)))
        if style=="gate" and law=="live" and t==17:
            # A fresh numeric load in the middle of a silent wave.
            blob=s.dump()
            s.clear()
            s.restore(blob)
            assert blob==s.dump()
            again=s.project(*before)
            assert all(torch.equal(a,b) for a,b in zip(old,again))
            assert not shift.any()
            proof=dict(bytes=len(blob),stamp=fingerprint(s.state[PATTERN],s.state[VOLT],
                                                        s.position),time=t)
            old=frame=again
            later=s.project(*after)
        a,_=s.tick(frame,"live" if law=="exchange" else law)
        tape.append(torch.where(live,a,-1))
        n=n+((a<4)&live)
        x,y=s.position.unbind(1)
        wall=torch.where(shift,alt[who,y,x],base[who,y,x]).eq(1)
        stop=torch.where(live[:,None],s.position,stop)
        # Only previously terminated lanes are held at their terminal position.
        s.position.copy_(stop)
        live=live&a.ne(ARRIVE)&~wall
        if t%16==15 and not live.any():
            break
    assert torch.isfinite(s.state[VOLT]).all() and s.state[VOLT].abs().max()<=.12501
    traces=["".join(ALPHA[c] for c in lane if c!=-1) for lane in torch.stack(tape,1).tolist()]
    return dict(path=traces,origin=pos.tolist(),finish=stop.tolist(),load=proof)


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
    s=Journey(tag,N,dev)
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
