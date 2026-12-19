"""Local stimulus generator. Only the practice file includes correct locations."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import string
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from visitkeys import reference,FIXTURE
from porthole_light import CENTRES,see

ALPHA=string.ascii_lowercase
PRACTICE=tuple(range(91012,91044))
TEST=tuple(range(835971,835977))
REPEAT=5317


def board(f,number,letter,left,shuffle,delay=0):
    # Evaluator-side initial condition. No Continue or focusing credit.
    d=f.Desk(seed=number,response="copy",left=left,shuffle=shuffle,delay=delay,copy_text=letter)
    d.page="answer"
    d.focus=True
    return d


def generate(f,root):
    path=root/"v2portholeschool"
    path.mkdir(exist_ok=False)
    cues=[]
    fields=[]
    centres=[]
    indices=[]
    hashes=[]
    for number in PRACTICE:
        for letter in ALPHA:
            d=board(f,number,letter,number%2==1,True)
            im=np.asarray(d.frame())
            view=see(im)
            assert view.pressed==0 and np.linalg.norm(view.position-[d.x,d.y])<1.
            hashes.append(sha256(im.tobytes()).digest())
            # Only here does the fixture supply a destination for supervision.
            xy=f.center(d.keys[letter])
            label,=np.flatnonzero((CENTRES==xy).all(1))
            cues.append(view.cue)
            fields.append(view.field)
            centres.append(xy)
            indices.append(label)
        if number%8==3:
            print("practice",len(cues),flush=True)
    assert len(set(hashes))==len(hashes)
    arrays=dict(cue=np.stack(cues),field=np.stack(fields),index=np.array(indices),
                xy=np.array(centres,dtype=np.float32))
    np.savez(path/"eyes.npz",**arrays)
    summary=dict(fixture=FIXTURE,n=len(hashes),boards=len(PRACTICE),
                 hash=sha256(b"".join(hashes)).hexdigest(),
                 array=sha256((path/"eyes.npz").read_bytes()).hexdigest())
    with (path/"receipt.json").open("x",encoding="utf8") as out:
        json.dump(summary,out)
    print(summary,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("fixture",type=Path)
    cli.add_argument("root",type=Path)
    opt=cli.parse_args()
    generate(reference(opt.fixture),opt.root)
