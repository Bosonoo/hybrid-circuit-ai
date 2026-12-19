"""Private training-only pixel and location targets for a known rendering style."""
from hashlib import sha256
import argparse
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from postmark_cases import SCHOOL,TARGETS,LETTERS
from postmark_optic import read_bands
from porthole_practice import board,PRACTICE
from visitkeys import reference,FIXTURE


def paint(f,s,k):
    # Same optical width, origin and colour. Check against full RGB separately.
    img=f.Image.new("RGB",(64,24),"#edf3f5" if k==0 else f.WHITE)
    pen=f.ImageDraw.Draw(img)
    font=f.font(18 if k==0 else 21)
    pen.text((4,12),s,font=font,fill=f.MUTED if k==0 else f.INK,anchor="lm")
    onset=[round(4+pen.textlength(s[:j],font=font)) for j in range(len(s))]
    if k:
        x=5+pen.textlength(s,font=font)
        pen.line((x,-1,x,25),f.TEAL,2)
    return np.array(img)[:,:,1],onset


def sample(f,name,i,check):
    pair=[paint(f,name,0)]
    pair.extend(paint(f,name[:j],1) for j in range(4))
    pixels=np.stack([d for d,_ in pair])
    if check:
        d=board(f,PRACTICE[i%32],name,i%2,True)
        for j in range(4):
            d.text=name[:j]
            real=read_bands(np.array(d.frame()))
            if not np.array_equal(real,pixels[[0,1+j]]):
                raise AssertionError(("optics",i,j,(real!=pixels[[0,1+j]]).sum((1,2))))
    loc=np.full((5,3),-1,np.int64)
    ids=np.full((5,3),26,np.int64)
    for j,(_,onsets) in enumerate(pair):
        for k,x in enumerate(onsets):
            loc[j,k]=x
            ids[j,k]=LETTERS.index(name[k])
    return pixels,loc,ids


def make(f,root):
    assert tuple(f.PALS)==TARGETS[:8]
    samples=[sample(f,s,i,i%128==0) for i,s in enumerate(SCHOOL)]
    folder=root/"v2postmarkschool"
    folder.mkdir(exist_ok=False)
    data=folder/"strips.npz"
    pixels,loc,ids=map(np.stack,zip(*samples))
    assert pixels.shape==(4096,5,24,64)
    np.savez(data,pixels=pixels,loc=loc,ids=ids)
    rec=dict(fixture=FIXTURE,n=len(SCHOOL),hash=sha256(data.read_bytes()).hexdigest(),full_pairs=128,
             words=sha256(" ".join(SCHOOL).encode()).hexdigest(),
             font=[list(f.font(k).getname()) for k in (18,21)])
    with (folder/"receipt.json").open("x",encoding="ascii") as g:
        json.dump(rec,g)
    print(rec)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    a=q.parse_args()
    make(reference(a.fixture),a.root)
