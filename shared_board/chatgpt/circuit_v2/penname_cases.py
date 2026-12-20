"""Private practice generator for PENNAME. This module is absent from the actor.

Isolated single capitals drawn on a five by seven grid. Each pair denotes
a column and a row. A new group starts with pressure up. This is an original
block-print teacher, not a sample of a person's handwriting.
"""
import hashlib
import json
import random
from string import ascii_uppercase
import numpy as np

GLYPHS={
 "A":"06 20 46  14 34", "B":"06 00 30 41 42 33 03  33 44 45 36 06",
 "C":"41 30 10 01 05 16 36 45", "D":"06 00 20 41 45 26 06",
 "E":"40 00 06 46  03 33", "F":"06 00 40  03 33",
 "G":"41 30 10 01 05 16 36 45 43 23", "H":"00 06  03 43  40 46",
 "I":"00 40  20 26  06 46", "J":"00 40  30 35 26 16 05",
 "K":"00 06  40 03 46", "L":"00 06 46",
 "M":"06 00 23 40 46", "N":"06 00 46 40",
 "O":"10 30 41 45 36 16 05 01 10", "P":"06 00 30 41 42 33 03",
 "Q":"10 30 41 45 36 16 05 01 10  24 46",
 "R":"06 00 30 41 42 33 03  23 46",
 "S":"41 30 10 01 02 13 33 44 45 36 16 05",
 "T":"00 40  20 26", "U":"00 05 16 36 45 40",
 "V":"00 26 40", "W":"00 16 23 36 40",
 "X":"00 46  40 06", "Y":"00 23 40  23 26",
 "Z":"00 40 06 46"," ":""}
ALPHABET=ascii_uppercase+" "
SHIFT=32
TICKS=96
SPLIT=6092701
PITCHES=(32,28,36)
TESTS=("full","rotate","drift","off")
assert "".join(GLYPHS)==ALPHABET


def paths(ch):
    line=GLYPHS[ch]
    return [np.array([(5*int(y[0])+6,5*int(y[1])) for y in row.split()],float)
            for row in line.split("  ")] if line else []


def spread(weight,ticks,minimum):
    lengths=np.array(weight,float)
    real=lengths/lengths.sum()*(ticks-len(lengths)*minimum)
    result=minimum+np.floor(real).astype(int)
    for j in (real-result).argsort(kind="stable")[::-1][:ticks-int(result.sum())]:
        result[j]+=1
    assert result.sum()==ticks and result.min()>=minimum
    return result


def demo(ch):
    # Pen-up moves are visible. Each stroke begins on a stationary contact.
    hands=paths(ch)
    now=np.array([0.,0.])
    trail=[now]
    pressure=[]
    def move(b,n,down):
        nonlocal now
        for u in np.arange(1,n+1)/n:
            trail.append(now+(b-now)*u)
            pressure.append(float(down))
        now=b
    lines=[]
    for line in hands:
        lines.append((now,line[0],False))
        for x,y in zip(line,line[1:]):
            lines.append((x,y,True))
        now=line[-1]
    last=np.array([float(SHIFT),0.])
    lines.append((now,last,False))
    lengths=[max(1.,np.linalg.norm(x-y)) for x,y,d in lines]
    counts=spread(lengths,TICKS-2*len(hands),2)
    now=trail[0]
    down=False
    for (x,y,draw),n in zip(lines,counts,strict=True):
        assert np.array_equal(now,x)
        if draw and not down:
            move(x,1,True)
        if not draw and down:
            move(x,1,False)
        move(y,n,draw)
        down=draw
    assert len(trail)==TICKS+1 and not down
    return np.array(trail),np.array(pressure)


def rows(seed):
    """48 held strings. Balanced and independent of the isolated-letter lessons."""
    rng=random.Random(SPLIT+seed*1009)
    for i in range(48):
        n=3+i%10
        word="".join(rng.choice(ascii_uppercase) for _ in range(n))
        if i%4==0:
            word=word[:1]+" "+word[1:]
        elif i%4==1:
            word=word[:1]+word
        yield dict(group=i,word=word,left=rng.randint(56,146),top=rng.randint(168,303),
            start=(rng.randint(13,786),rng.randint(13,435)),other=28 if i%2==0 else 36)


def layout(seed,i,pitch=32):
    r=random.Random(419479+seed*331+i*4093)
    return dict(left=r.randrange(60,145),top=r.randrange(165,301),pitch=pitch)


def lock():
    items=[list(rows(i)) for i in (1,2,3)]
    assert len({r["word"] for group in items for r in group})==144
    assert all(set("".join(r["word"] for r in group))==set(ALPHABET) for group in items)
    screens=[layout(i,j) for i in (1,2,3) for j in range(144+36)]
    proof=json.dumps([GLYPHS,TICKS,SHIFT,items,screens,TESTS],sort_keys=True).encode()
    return hashlib.sha256(proof).hexdigest()


if __name__=="__main__":
    print("cases",lock())
    samples=[demo(k)[0] for k in ALPHABET]
    print("samples",len(samples),max(np.linalg.norm(np.diff(x,axis=0),axis=1).max() for x in samples))
