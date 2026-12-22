"""JOINLINER. Practice labels and independent boundary tests. No actor imports."""
from pathlib import Path
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinline_cases import (SITES,ARMS,FOLLOW,SALT,PROMPTS,ask,key,judge,offered,compare,aggregate,c)
import joinline_cases as original

EXTRA=("shuffle","consume")
MARKS=("empty","spaced","newline","wrap")
ENDINGS=tuple(itertools.product((0,1),(0,1),MARKS))
CONTROLS=("own","shuffle","base")


def ids(s):
    return -1 if not s else 97 if s=="\n" else ord(s)-32


def lessons(test=False):
    # These explicit typography lessons use a small supplied glyph convention.
    # Left and right pools are varied separately. A duplicate Latin letter
    # class is held out by glyph, with overlapping controls for space and absence.
    left=((""," ","[","/"),("P","y","7","!")) if test else (
          (""," ","(","-"),("A","b","3","."))
    right=(("\n"," ",":","/"),("T","q","2","'")) if test else (
           ("\n"," ",",","-"),("C","d","8",'"'))
    return tuple((ids(a),ids(b),int(i and j))
       for i,u in enumerate(left) for j,v in enumerate(right)
       for a in u for b in v)


def sequence(q):
    return original.sequence(q)+(EXTRA if q!=3 else ())


def challenge(doc,mark):
    assert mark in MARKS
    if mark=="empty":
        return ""
    if mark=="spaced":
        return doc.rstrip()+" "
    if mark=="newline":
        return doc.rstrip()+"\n"
    return doc.rstrip()+"\n"+"W"*63+"!"


def separate(doc,text):
    if not text.strip():
        return 0
    occupied=bool(doc and not doc[-1].isspace())
    return int(text.startswith(" ") and not text[1].isspace()) if occupied else int(not text[0].isspace())


def difference(a,b):
    for j,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            return j
    return min(len(a),len(b)) if len(a)!=len(b) else -1


def lock(practice):
    assert len(ENDINGS)==16 and len(lessons())==len(lessons(True))==64
    assert sum(y for a,b,y in lessons())==16
    return c.signature([original.lock(practice),lessons(),lessons(True),EXTRA,
           [challenge("pilot",k) for k in MARKS],ENDINGS,CONTROLS,60437,0.5])
