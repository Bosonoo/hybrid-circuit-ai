"""FOLDOUTR passing features between two views. Synthetic, no OS or writer."""
import os
import sys
from pathlib import Path
from hashlib import sha256
from time import monotonic
import json
import random
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foldout_run as prior
from foldout_run import w,room,write,stamp,N,eye,ROOT
import foldoutr_cell as cell

TEXT="In the quiet lobby, a blue clock showed five. Next to it was a small jar of wax pencils. Ellie put a little note by the bookcase and went out into the cold. Two sparrows settled on the wall. They watched a man in a green jacket fix his bicycle."
PAIR=("prose","shuffled","shift","keys","keyshuffle")
ARMS=("wide",*PAIR,"gone","swap","card")
FACES=(2,3,4,5)


def digest(b):return sha256(b).hexdigest()


def read(path):return json.loads(path.read_bytes())


def state(root,seed,atlas,lens,face,reverse):
    earlier=(0,1,0)[seed-1]
    rng=random.Random(774013+101*seed+face)
    order=[chr(k) for k in range(32,127)]
    rng.shuffle(order)
    key="".join(order)
    def shuffle(s):
        f=list(s)
        rng.shuffle(f)
        return "".join(f)
    pairs=((TEXT,TEXT),(TEXT,shuffle(TEXT)),(TEXT,TEXT[63]+TEXT[:63]+TEXT[64:]),(key,key),(key,shuffle(key)))
    def light(font,content):return w.frame(w.desk(atlas,font,seed),content)
    states={}
    info={}
    for name,(s,t)in zip(PAIR,pairs,strict=True):
        x,y=light(earlier,s),light(face,t)
        assert eye.observe(lens,x)==s
        a=cell.imprint(lens,x,y)
        assert a is not None and a.count.sum()==len(t) and np.isfinite(a.template).all()
        f=root/("contact%d_"%face+name+".bin")
        assert a.template.shape==(129,95)and a.count.shape==(95,)
        full=a.template.astype("<f4").tobytes()+a.count.astype("<i4").tobytes()
        if not reverse and not f.is_file():
            with f.open("xb") as out:out.write(full)
        assert full==f.read_bytes()
        if reverse:
            restored=f.read_bytes()
            a=cell.Pair(np.frombuffer(restored,"<f4",129*95).reshape(129,95).copy(),
                        np.frombuffer(restored,"<i4",95,129*95*4).copy())
        states[name]=a
        info[name]=dict(earlier=earlier,before=digest(x.tobytes()),after=digest(y.tobytes()),
             contact=digest(full),different=sum(z!=b for z,b in zip(s,t,strict=True)),
             cells=len(s),active=int((a.count>0).sum()),size=len(full))
    return states,info


def frames(h,seed,layout,atlas,messages,reverse):
    source=h/("v2foldout"+str(seed))
    p=source/("face%d.json"%layout)
    assert read(source/("verified%d.json"%layout))==dict(order="reversed",digest=stamp(p))
    cases=read(p)["cases"]
    for i in (reversed(range(N)) if reverse else range(N)):
        line=messages[i][-1]
        desk=w.desk(atlas,layout,32701*seed+i)
        rgb=w.frame(desk,line)
        assert digest(rgb.tobytes())==cases[i]["screen"]
        x=cell.fields(rgb)
        assert x.shape==(len(line),129)
        desk.wish="changed hidden field"
        desk.selected=(messages[i][1]+1)%3
        # All controls are upstream of all templates.
        patched=rgb.copy()
        patched[300:420,20:740]=50+seed
        patched[118:199,18:732]=140+seed
        assert np.array_equal(x,cell.fields(patched))
        patched[90:94,60:710]=255
        assert cell.fields(patched)is None and cell.fields(rgb[:270])is None
        patched=rgb.copy()
        patched[241:244,78:667]=255
        assert cell.fields(patched)is None
        yield i,x,cases[i]


def examine(h,seed,layout,atlas,weights,tok,states,messages,reverse):
    memo={}
    card=eye.card(w.reference(w.desk(atlas,layout,seed),range(95)))
    for face in (FACES if layout<=1 else (layout,)):
        memo[face]=[None]*N
    sig=w.cases.signature
    for i,x,previous in frames(h,seed,layout,atlas,messages,reverse):
        row=messages[i]
        s=row[-1]
        base=cell.currents(weights,x)
        optical=cell.read(base,x)
        reference=cell.read(cell.currents(card,x),x)
        assert reference==s
        if i<4:assert np.allclose(np.linalg.norm(x,axis=1),1.,atol=5.e-6)
        cache={}
        def compare(text):
            if text not in cache:
                ids=tuple(v+8 for v in tok.encode(text).ids)
                signature=sig(ids)
                cache[text]=[sum(a==b for a,b in zip(s,text,strict=True)),int(text==s),int(signature==previous["goal"]),signature]
            return cache[text]
        assert compare(optical)[3]==previous["arms"]["wide"]["code"]
        assert compare(reference)[3]==previous["goal"]
        for face,examples in memo.items():
            powers=states[face]
            swapped=states[face^1]
            panel={}
            for arm in ARMS:
                if arm=="card":text=reference
                elif arm in ("gone","wide"):text=optical
                else:
                    contact=powers[arm]if arm!="swap"else swapped["keys"]
                    text=cell.read(base,x,contact)
                if arm=="gone":
                    # Physically remove all temporary evidence.
                    silence=cell.Pair(np.zeros_like(powers["keys"].template),np.zeros_like(powers["keys"].count))
                    assert cell.read(base,x,silence)==optical
                panel[arm]=compare(text)
            needed=np.array([ord(ch)-32 for ch in s])
            unseen=int(np.count_nonzero(powers["prose"].count[needed]==0))
            examples[i]=dict(form=row[0],j=row[1],q=row[2],d=row[3],size=len(s),absent=unseen,results=panel)
    return memo


def run(h,seed,reverse):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and seed in (1,2,3)
    root=h/("v2foldoutr"+str(seed))
    room.wait_disk(h)
    if not reverse:root.mkdir(exist_ok=True)
    atlas,weights,tok,proof=prior.setup(h)
    messages=list(w.stream())
    assert len(messages)==len({m[-1]for m in messages})==N and TEXT not in [m[-1]for m in messages]
    methods={k:stamp(ROOT/(k+".py"))for k in ("foldoutr_cell","foldoutr_run","foldout_run","foldout_cell",
                  "foldout_world","keyway_cell","keyway_world","doorway_world","incharacter_cases")}
    assert np.allclose(np.linalg.norm(weights,axis=0),1.,atol=1.e-5)
    states={}
    for face in FACES:
        states[face],details=state(root,seed,atlas,weights,face,reverse)
        f=root/("support%d.json"%face)
        if reverse:assert f.is_file()
        write(f,dict(seed=seed,face=face,proof=proof,code=methods,pairs=details))
    for layout in (reversed(range(6))if reverse else (2,3,4,5,0,1)):
        now=monotonic()
        room.wait_disk(h)
        out=examine(h,seed,layout,atlas,weights,tok,states,messages,reverse)
        for face,results in out.items():
            f=root/("answer%d_%d.json"%(face,layout))
            if reverse:assert f.is_file()
            write(f,dict(seed=seed,layout=layout,face=face,support=stamp(root/("support%d.json"%face)),rows=results))
            if reverse:write(root/("verified%d_%d.json"%(face,layout)),dict(order="reversed",digest=stamp(f)))
        print(seed,layout,reverse,len(out),round(monotonic()-now,2),flush=True)


if __name__=="__main__":
    assert sys.argv[3]in ("exam","replay")
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3]=="replay")
