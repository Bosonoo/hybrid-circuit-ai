"""R3FOCUS. Re-use fixed learned weights, replace only the lexical contact rule."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from focus_cell import build,CODE,PARENTS,checksum,packed,sequence
from mep_model import ARMS
from mep_world import TEST,glyphs,lexicon,AT
from mep_exam import load,store,OUT,materials,test,latency,signature
from seek_exam import positions,forms

TAGS=tuple(f+a+i for i in "12345678" for a in "DCFABHS" for f in "CG")
SALT=((276977,834497),(412503,998237))
EXTRA=(418139,641813)
LAW=("plain","open")
PATTERNS=(
 "Please {} the drawing now.","Could you {} my drawing?",
 "Here please {} this drawing.","On this drawing {} it please.",
 "This drawing please {} it.","Can you {} the drawing for me?",
 "I want you to {} my drawing.","Try to {} the drawing now.")
PROMPTS=(
 "Please {} the {item} now.","Could you {} my {item}?",
 "Here please {} this {item}.","On this {item} {} it please.",
 "This {item} please {} it.","Can you {} the {item} for me?",
 "I want you to {} my {item}.","Try to {} the {item} now.")
NOUN=("sticker","card","flower","page","badge","sign","icon","border")


def challenge(salt,tricky):
    d,second,y,_=sequence(salt,TEST,"away",shots=1,witness=True)
    # Only the generator supplies text. Replace every invented word and
    # phrase, maintaining full matches within the same quartet and rival.
    m,ident=positions(torch.cat((d.text,second[:,None]),1))
    half=len(lexicon(True))//2
    alphabet="abcdefghijklmnopqrstuvwx"
    names=[a+"ori"+alphabet[j//24]+alphabet[j%24]+"ul" for a in "rz" for j in range(half)]
    assert not set(names)&set(lexicon(True)+lexicon(False))
    r=np.random.default_rng(salt+931)
    clause=r.integers(0,len(PATTERNS),(TEST//4,20)).repeat(4,0)
    noun=r.integers(0,len(NOUN),(TEST//4,20)).repeat(4,0)
    recipes=PROMPTS if tricky else PATTERNS
    raw=np.stack([glyphs(recipes[j].format(names[k],item=NOUN[l])) for j,k,l in zip(
        clause.flatten(),ident.numpy().flatten(),noun.flatten(),strict=True)])
    text=torch.from_numpy(raw.reshape(TEST,20,9,10))
    assert text.view(TEST//4,4,20,9,10).eq(text[::4,None]).all()
    w=d._replace(text=text[:,:-1])
    other=text[:,-1]
    goal=torch.from_numpy(np.stack([glyphs(names[j])[0] for j in ident[:,AT[0]].tolist()]))
    return w,other,y,goal,signature(*w,other,y,goal)


def extra(world):
    return dict(shared=challenge(world,False),changing=challenge(world,True))


def source(index):
    return {s:materials(s) for s in SALT[index]},extra(EXTRA[index])


@torch.inference_mode()
def run(tag,decks,blind):
    parent=PARENTS[int(tag[2:])]
    net,proof=build(tag)
    before=checksum(net)
    t0=time.time()
    panels={}
    controls={}
    for s,items in decks.items():
        panels[str(s)]={k:test(net,tag[1],k,trial) for k,trial in items.items()}
    for k,trial in blind.items():
        panels[k]=test(net,tag[1],"away",trial)
    speed=latency(net,next(iter(decks.values()))["away"][0])
    # Same fixed detector and body in these mechanism checks.
    for variant in LAW:
        net.variant=variant
        arm={str(s):test(net,tag[1],"away",d["away"]) for s,d in decks.items()}
        arm.update({k:test(net,tag[1],"away",trial) for k,trial in blind.items()})
        controls[variant]=arm
    net.variant="full"
    assert checksum(net)==before
    base=load(OUT/parent/(tag+"_fit.json"))
    store(OUT/CODE/(tag+"_test.json"),dict(tag=tag,parent=parent,body=base["model"],
               model=before,practice=proof,panels=panels,controls=controls,
               latency_ns=speed,started=int(t0),ended=int(time.time())))
    print(tag,round(time.time()-t0,1),"seconds",flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=TAGS)
    args=cli.parse_args()
    for j in range(2):
        part=[t for t in args.jobs if (int(t[2:])>3)==j]
        if part:
            decks,blind=source(j)
            for tag in part:
                run(tag,decks,blind)
            del decks,blind
