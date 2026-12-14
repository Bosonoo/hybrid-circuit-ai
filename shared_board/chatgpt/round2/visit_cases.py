"""B1c. Two hypothetical editions of one visit. No model code."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from scenes import COLOURS,TELL,CORRECT,FAV,scene
from lessons import ans,Q,words
from spatial_book import SHAPES,ONE,expand
from refer_panels import coin

PAIRS = 60
SALT = 719242
LENS = (40,40,40,180,320,40,40,180,40,40)
QUESTIONS = ("What is my dog called?","What is my favourite colour?")


def seal(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:32]


def display(rng):
    # Same bounds as J2 with a full column-level balance of each
    # colour's left-to-right rank. Reject clipping at the left edge.
    raw = scene(rng,PAIRS,True)
    while True:
        bad = (raw.xy<10).any((1,2)) | (np.diff(np.sort(raw.xy[:,:,0]),axis=1)==0).any(1)
        if not bad.any():
            break
        other = scene(rng,int(bad.sum()),True)
        for a,b in zip(raw,other):
            a[bad] = b
    styles = rng.integers(4,size=(PAIRS,3))
    rows = []
    order = np.argsort(raw.xy[:,:,0],axis=1)
    sorted_x = raw.xy[np.arange(PAIRS)[:,None],order]
    for j,(xy,pos,style) in enumerate(zip(sorted_x,raw.start,styles)):
        rank = np.roll(np.arange(3),j//3%3)
        rows.append(dict(xy=xy[rank].tolist(),hand=pos.tolist(),styles=style.tolist()))
    return rows


def generate(d,c,seed):
    rng = np.random.default_rng([SALT,seed])
    used = set(x.lower() for x in c.pool)|set(v.lower() for v in d["novel"])
    used.update(v.lower() for family in d["values"] for v in family)
    names = []
    while len(names)<PAIRS:
        value = coin(rng).lower()
        if value not in used:
            used.add(value)
            names.append(value.capitalize())
    first,second = display(rng),display(rng)
    shapes = rng.permutation(np.arange(PAIRS)%10)
    # Counterbalance desired button rank without predicting it from
    # the correction. Rotate alternatives and choose the target of the
    # actual named click independently of the corrected hue.
    click = np.arange(PAIRS)%3
    for j in range(3):
        group = np.where((np.arange(PAIRS)//3)%3==j)[0]
        click[group] = rng.permutation(click[group])
    out = []
    for side in range(2):
        for i in range(PAIRS):
            old,goal,tap = i%3,(i+1+side)%3,int(click[i])
            sh,name = int(shapes[i]),names[i]
            prompt = [f"My dog is called {name}.", TELL.format(v=COLOURS[old]),
                      CORRECT.format(v=COLOURS[goal]),f"Click the {COLOURS[tap]} button.",
                      expand(ONE[0],sh),*QUESTIONS,FAV[0],*QUESTIONS]
            assert all(len(words(q))<=Q for q in prompt)
            answers = [ans(d,0).format(v=name),ans(d,5).format(v=COLOURS[goal])]
            out.append(dict(pair=i,side=side,click=tap,new=goal,old=old,i=sh,j=-1,r=0,
                            before=first[i],after=second[i],texts=prompt,expected=answers))
    validate(out)
    return out


def validate(out):
    n = PAIRS
    assert len(out)==2*n
    for i,(x,y) in enumerate(zip(out,out[n:])):
        assert x["pair"]==i==y["pair"] and x["side"]==0 and y["side"]==1
        assert {k:v for k,v in x.items() if k not in ("side","texts","new","expected")}=={
            k:v for k,v in y.items() if k not in ("side","texts","new","expected")}
        assert len(x["texts"])==len(y["texts"])==len(LENS)
        assert [j for j,(a,b) in enumerate(zip(x["texts"],y["texts"])) if a!=b]==[2]
        assert x["expected"][0]==y["expected"][0] and x["expected"][1]!=y["expected"][1]
        assert {x["new"],y["new"],x["old"]}=={0,1,2}
    for part in out[:n],out[n:]:
        assert len({a["expected"][0] for a in part})==n
        for k,count in [("click",3),("new",3),("old",3),("i",len(SHAPES))]:
            assert np.bincount([a[k] for a in part]).tolist()==[n//count]*count
        for key,goal in (("before","click"),("after","new")):
            xy = np.array([a[key]["xy"] for a in part])
            ranks = xy[:,:,0].argsort(1).argsort(1)
            desired = ranks[np.arange(n),np.asarray([a[goal] for a in part])]
            assert not (xy%2).any() and np.bincount(desired).tolist()==[n//3]*3
            assert len(set(map(tuple,xy.reshape(n,-1))))==n
