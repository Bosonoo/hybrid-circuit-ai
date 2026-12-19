"""HOLDPAGE. Fixture-side drawing, lesson groups and training cases."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256
import random
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_world import HELD,PRACTICE,Q,OBJECTS,mark
from envelope_world import train_row,groups,create
from visitkeys import reference,FIXTURE

CONDITIONS=("original","left","shuffle","delay","drop","combined")
MODES=("point","copy","type")


def plans():
    rng=random.Random(497631)
    reserved=set(q for d in groups() for q in (d["rename"] or []))
    pool=rng.sample([v for v in HELD if v not in reserved],128)
    for j in range(32):
        purpose=CONDITIONS[j//4] if j<24 else "control"
        left=purpose in ("left","combined")
        shuffle=purpose in ("shuffle","combined","control")
        drop=purpose in ("drop","combined")
        wait=purpose in ("delay","combined")
        novel=bool((j//2)%2)
        yield dict(label=purpose,fresh=novel,group=j,layout=860003+431*j,receive_form=bool(j%2),left=left,
                   delay=16*int(wait),drop=drop,rename=pool[j*3:j*3+3] if novel else None,
                   shuffle=shuffle,alternative=pool[96+j])


def task(f,plan,rev,role,mode):
    # The fixture displays exactly the same lesson until the Continue release.
    d=create(f,plan,rev,role)
    if plan["rename"]:
        d.names=plan["rename"].copy()
        random.Random(123701+plan["layout"]).shuffle(d.names)
        d.tiles=dict(zip(d.names,d.tiles.values()))
    d.keys=f.keyboard(origin=(48 if plan["left"] else 432,277),
                      shuffled=plan["layout"]+237 if plan["shuffle"] else None)
    d.mode=mode
    if mode=="copy":
        if plan["label"]=="control":
            assert plan["alternative"] not in d.names
            d._gold=plan["alternative"]
        d.sample=d._gold
    return d


def cue(f,font,words):
    # Render centered visual name samples. Centre is a fixture property during
    # training only. No tile number reaches the projection.
    pixels=f.Image.new("RGB",(576,40),"white")
    pen=f.ImageDraw.Draw(pixels)
    tag=np.zeros(576,np.uint8)
    for start,word in zip((80.5,272.5,464.5),words):
        pen.text((start,20),word,font=font,fill=f.INK,anchor="mm")
        origin=start-pen.textlength(word,font=font)/2
        for i,c in enumerate(word):
            j=round(origin+pen.textlength(word[:i],font=font))+3
            tag[j:j+3]=ord(c)-96
    return np.asarray(pixels)[:,:,1],tag


def build(root,f):
    from hold_light import view
    rng=random.Random(7351069)
    lines=[];targets=[];signals=[]
    for i in range(1024):
        words=rng.sample(PRACTICE,3)
        question=rng.choice(Q[i%3]).format(o=rng.choice(OBJECTS),p=rng.choice(OBJECTS))
        x,y=train_row(f,f.font(28,True),question,243)
        ink,tags=cue(f,f.font(24,True),words)
        lines.extend((x,ink));targets.extend((y,tags))
        mode=MODES[i%3]
        d=f.Desk(seed=i,ask=("giver","receiver","other")[rng.randrange(3)],response=mode,
                 left=bool(i%2),shuffle=True)
        d.page="answer"
        d.question=question
        if mode=="copy":
            d.sample=words[0]
        if mode=="point":
            d.tiles=dict(zip(words,d.tiles.values()))
        signals.append(view(np.array(d.frame())))
    out=root/"v2holdschool"
    out.mkdir()
    path=out/"extra.npz"
    vals=dict(ink=np.stack(lines),target=np.stack(targets),signals=np.stack(signals),
              mode=(np.arange(1024)%3).astype(np.int64))
    with path.open("xb") as f:
        np.savez(f,**vals)
    record={key:mark(x) for key,x in vals.items()}
    with (out/"receipt.json").open("x") as fp:
        json.dump(dict(lines=2048,panels=1024,fixture=FIXTURE,array=sha256(path.read_bytes()).hexdigest(),**record),fp)
    print("training panels",len(signals),len(lines),record["ink"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fixture",type=Path)
    p.add_argument("data",type=Path)
    s=p.parse_args()
    build(s.data,reference(s.fixture))
