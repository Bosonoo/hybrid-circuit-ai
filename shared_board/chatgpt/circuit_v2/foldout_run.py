"""FOLDOUT. Compare two views of the same text, with no language answers."""
from pathlib import Path
import sys
import os
import time
import random
import json
from hashlib import sha256
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent))
import foldout_cell as eye
import foldout_world as w
import keyway_world as original
import local_headroom as room

ROOT=Path(__file__).resolve().parent
MODES=("tail","wide","card","shuffled")
N=867
STRING="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def stamp(p):return sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    raw=json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode("ascii")
    if p.exists():
        if p.read_bytes()!=raw:raise ValueError("mismatch with earlier result")
    else:
        with p.open("xb")as f:f.write(raw)


def setup(h):
    atlas,mark=original.atlas(h)
    f=h/"v2keywaylens"
    lens=f/"lines.npz"
    letter=h/"v2books/edition1/alphabet.json"
    record=json.loads((f/"fit.json").read_bytes())
    assert record["weights"]==stamp(lens)and record["atlas"]==mark and stamp(letter)==STRING
    with np.load(lens,allow_pickle=False)as arrays:weights=arrays["light"].copy()
    assert weights.shape==(129,190)and weights.size==24510
    return atlas,weights,Tokenizer.from_file(str(letter)),dict(atlas=mark,light=stamp(lens),tokenizer=STRING)


def exercise(h,seed,face,messages,atlas,weights,tok,evidence,reverse):
    order=list(range(95))
    random.Random(1944881+301*seed+face).shuffle(order)
    ref=w.desk(atlas,face,seed)
    card=eye.card(w.reference(ref,range(95)))
    sham=eye.card(w.reference(ref,order))
    lenses=(weights,weights,card,sham)
    codes=[sha256(l.tobytes()).hexdigest()for l in lenses]
    assert codes[0]==codes[1]and codes[2]!=codes[3]
    def encode(q):return tuple(v+8 for v in tok.encode(q).ids)
    code=w.cases.signature
    results={}
    files={}
    for m in ("foldout_cell","foldout_world","foldout_run","keyway_cell","keyway_world",
              "doorway_world","ribbon_world","incharacter_cases","incharacter_lesson"):
        files[m]=stamp(ROOT/(m+".py"))
    for k in (reversed(range(N)) if reverse else range(N)):
        form,j,q,d,line=messages[k]
        panel=w.desk(atlas,face,32701*seed+k)
        rgb=w.frame(panel,line)
        old=w.frame(panel,line,False)
        ids=encode(line)
        assert len(ids)and all(8<=v<4096 for v in ids)
        unseen=results[k]=dict(form=form,j=j,q=q,change=d,goal=code(ids),size=len(line),
                                screen=sha256(rgb.tobytes()).hexdigest(),arms={})
        # Three negative presentations on every item. Erase arrivals,
        # remove an end mark even on a short request, crop one row.
        missing=rgb.copy()
        missing[90:94,60:710]=255
        partial=rgb.copy()
        partial[241:244,78:667]=255
        damaged=rgb[:270,:,:]
        other=rgb.copy()
        other[300:420,20:740]=50+seed
        other[118:199,18:732]=140+seed
        panel.wish="changed hidden field"
        panel.selected=(j+1)%3
        for mode,light in zip(MODES,lenses,strict=True):
            text=eye.tail(light,old)if mode=="tail"else eye.observe(light,rgb)
            assert text is not None and len(text)==(min(len(line),72)if mode=="tail"else len(line))
            read=encode(text)
            start=line[-len(text):]if mode=="tail"else line
            found=dict(match=int(line==text),piece=int(read==ids),code=code(read),
                correct=sum(x==y for x,y in zip(start,text,strict=True)),light=len(text))
            if mode!="tail":
                found.update(same=int(eye.observe(light,other)==text),
                     unsigned=int(eye.observe(light,missing)is not None),
                     truncated=int(eye.observe(light,damaged)is not None),
                     row=int(eye.observe(light,partial)is not None))
            unseen["arms"][mode]=found
    return dict(seed=seed,face=face,files=files,proof=evidence,keys=codes,
                cases=[results[j]for j in range(N)])


def run(h,seed,back):
    assert sys.flags.isolated and not sys.flags.optimize and seed in (1,2,3)
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    p=h/("v2foldout"+str(seed))
    if not back:p.mkdir(exist_ok=True)
    atlas,weights,tok,proof=setup(h)
    messages=list(w.stream())
    assert len(messages)==len(set(row[-1]for row in messages))==N
    for face in (reversed(range(6))if back else range(6)):
        room.wait_disk(h)
        start=time.monotonic()
        data=exercise(h,seed,face,messages,atlas,weights,tok,proof,back)
        file=p/("face"+str(face)+".json")
        if back:assert file.exists()
        room.wait_disk(h)
        write(file,data)
        if back:write(p/("verified"+str(face)+".json"),dict(order="reversed",digest=stamp(file)))
        print(seed,face,back,stamp(file)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("exam","replay")
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3]=="replay")
