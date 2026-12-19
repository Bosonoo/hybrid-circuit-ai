"""Fixed synthetic two-page visits. Targets are confined to this test."""
from random import Random
from desk_words import COLOURS,OBJECTS

SALT=71778461
COPY="Please give me back exactly these words:"
COLOUR="Name the colour in the note in one word:"
assert len(COPY)==len(COLOUR)==40


def cases(n):
    if n not in (8,64):
        raise ValueError("visit count")
    r=Random(SALT)
    seen=set()
    rows=[]
    while len(rows)<n:
        a,b,c,d=r.sample(OBJECTS,4)
        x,y,z=r.sample(COLOURS,3)
        if (a,b) in seen:
            continue
        seen.add((a,b))
        for colour in (x,y):
            rows.append((f"{colour} {a} {b}.",f"{z} {c} {d}."))
    return rows


def copy_ok(value,wanted):
    return bool(wanted and value==wanted)


def first(text):
    return (text.split() or [""])[0].casefold().rstrip(".?!")


def match(value,wanted,kind):
    if kind=="copy":
        return copy_ok(value,wanted)
    if kind!="colour":
        raise ValueError("question")
    return bool(first(wanted) in COLOURS and value.strip().casefold().rstrip(".?!")==first(wanted))
