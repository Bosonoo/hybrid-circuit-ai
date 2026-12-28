"""CARTPATH. Diagnostic drafts end strictly before the final sentence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import c,deck,pin,EVENTS,OPEN,ACTION
from foundry_grade import words

REPHRASED=(
    ("The gate stopped two friends from going in.","A family could not enter the concert."),
    ("It was too dark for the dancers to see their marks.","Someone was trying to read in the dark."),
    ("The children needed a signal to go to lunch.","The players had to wait for a signal to run."),
    ("Some singers were getting too warm.","A dog was looking for a way to cool down."),
    ("The ducks could find no water to swim in.","The children wanted to sail their boats."),
    ("A family was at the station waiting to get on.","A worker saw a box blocking the track."),
    ("A painter wanted to get to the roof.","A cook wanted to take soup upstairs."),
    ("A cart needed a way across the river.","Two walkers wanted to get across the river."),
)
NEUTRAL="There was something to do."
ARMS=("free","start0","start1","close0","close1","new0","new1","neutral")
PANELS=("start","close","new")


def prefix(z,k):
    if k=="free":return ""
    assert k in ARMS
    t=z[1][z[3]]
    v=z[6][0]
    x=EVENTS[t]
    need=NEUTRAL if k=="neutral"else (REPHRASED[t]if k.startswith("new")else x.problem)[int(k[-1])]
    parts=(c.text(OPEN[0],v),need,c.text(ACTION[0],v),x.result.capitalize()+".")
    return " ".join(parts[:2]if k.startswith("start")else parts)


def check():
    old={words(p)for e in EVENTS for p in e.problem}
    new={words(p)for pair in REPHRASED for p in pair}
    assert len(old)==len(new)==16 and not old&new
    data=[]
    for z in deck()[48:]:
        d={k:prefix(z,k)for k in ARMS}
        assert len(set(d.values()))==8
        for k,line in d.items():
            assert line.count(".")== (0 if k=="free"else 2 if k.startswith("start")else 4)
            assert not any(f in line for e in EVENTS for f in e.finish)
        data.append(d)
    return pin(data)


if __name__=="__main__":print(check())
