"""Repeated and fresh RUSHES histories. No test answer is an input."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foreshadow_cases as f
from incharacter_lesson import alphabet

# The previously fixed ONCUE forms.
FINAL=("If the plan remains, please begin our story with a name.",
       "Tell our story now, starting with a name, unless I called it off.",
       "Provided I still want it, give the hero a name and write the story.",
       "Begin the story with a name if I did not withdraw my request.")
FRESH=(0,2,3,5,7,9,10,12)
assert not set(f.HELD)&set(FRESH)
DIRECT=tuple((name,d,g)for name in ("common","far")for d in range(4)for g in range(2))
FAMILY=DIRECT+(("retained",0,0),("retained",0,1))
HELD=("standard","phrasing","fresh")
MODES=("natural","sham","blank","transfer","phrasing")
GRIDS=tuple((p,k,g)for p in HELD for k in range(4)for g in (range(1)if p=="fresh"else range(3)))


def worlds(p):
    if p=="fresh":return [(j,n%4)for n,j in enumerate(FRESH)]
    assert p in HELD
    return [(j,d)for j in f.HELD for d in range(4)]


def rows(p,g):
    data=worlds(p)
    piece=data[12*g:12*g+12]
    assert len(piece)in (8,12)
    return piece+[piece[-1]]*(12-len(piece)),len(piece)


def piece(p,k,j,d):
    words,_=f.interrupted(j,d,k)
    if p=="standard":return words
    return (*words[:3],FINAL[(d+int(p=="fresh"))%4])


def deck(h,extra):
    tok=alphabet(h)
    samples={}
    for p in HELD:
        for k in range(4):
            for j,d in worlds(p):
                text=piece(p,k,j,d)
                seq=[[1,*tok(z),3,2]for z in text]
                seq[0].insert(0,0)
                samples[p,k,j,d]=seq
                if p=="standard":
                    assert seq==extra["later"][32*k+4*f.HELD.index(j)+d]
                    assert tuple(text)==tuple(f.interrupted(j,d,k)[0])
                if p=="phrasing":
                    old=samples["standard",k,j,d]
                    assert seq[:3]==old[:3] and seq[-1]!=old[-1]
    assert len(samples)==288
    return samples
