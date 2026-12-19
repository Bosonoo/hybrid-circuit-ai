"""A wider synthetic page. Paired equal-length notes hide the answer in the prefix."""
from random import Random
from hashlib import sha256
import json

SALT=81206137
COLOURS=[("blue","pink"),("green","white"),("grey","gold"),("orange","purple")]
STUFF="kite ladder scarf fox turtle glove pebble coin flag jacket crown button whistle watch clock lamp".split()
TAIL="in the garden|by the lake|near the wall|on the path|in the old tree|behind the shed|on the gate|beside the hut".split("|")


def cases():
    rng=Random(SALT)
    items=STUFF[:]
    rng.shuffle(items)
    for i,obj in enumerate(items):
        a,b=rng.sample(COLOURS[i%4],2)
        c,d=rng.sample([v for pair in COLOURS for v in pair if v not in (a,b)],2)
        extra,aside=rng.sample([v for v in STUFF if v!=obj],2)
        place=rng.choice(TAIL)
        distraction=f"{d} {aside}."
        for k in (a,b):
            note=f"{k} {obj}. {c} {extra}. {place}."
            assert 30<=len(note)<=56
            r=dict(index=i,initial=(i//4+i)%4,note=note,aside=distraction,
                   write="Put these words in my notes: "+note,
                   interrupt="Now in our chat type: "+distraction,
                   colour="Open my notebook. Tell me the first colour here in chat.",
                   copy="Look in my notes. Copy the entire note into chat.")
            assert max(map(len,[r[v] for v in ("write","interrupt","colour","copy")]))<=95
            yield r


def answer(text,task):
    return text if task=="copy" else text.split()[0]+"."


def marker():
    a=list(cases())
    assert len({r["note"] for r in a})==len(a)==32
    for u,v in zip(a[::2],a[1::2],strict=True):
        assert len(u["note"])==len(v["note"]) and u["note"][-16:]==v["note"][-16:]
        assert all(u[k]==v[k] for k in ("copy","colour","aside","initial","interrupt"))
    return sha256(json.dumps(a,sort_keys=True,separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(marker())
