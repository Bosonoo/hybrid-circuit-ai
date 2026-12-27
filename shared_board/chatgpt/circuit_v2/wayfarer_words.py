"""Paired registered request forms. Held prompts are built locally for examination only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as c

PRACTICE=(
    c.QUESTIONS[0],
    "Go from {0} on {1}.",
    "From {0}, ride {1}.",
    "From {0}, take {1}.",
    "Start at {0}. Take {1}.",
    "Start at {0}. Ride {1}.",
    "Take {1} at {0}.",
    "Ride {1} from {0}.",
    "At {0} on {1}. Where?",
    "At {0} by {1}. Where?",
    "Which stop? {0} on {1}.",
    "Which stop? {1} from {0}.",
    "Where? {0} via {1}.",
    "Where? {1} at {0}.",
    "Where next on {1} from {0}?",
    "Where next from {0} on {1}?",
    "From {0} by {1}. Next?",
    "From {0} via {1}. Which stop?",
    "On {1} from {0}?",
    "Via {1} from {0}?",
    "By {1} at {0}, where?",
    "On {1} at {0}, where?",
    "Use {1} from {0}.",
    "Use {1}. Start at {0}.",
)
HELD=(*c.QUESTIONS[1:],
    "Which stop by {1} from {0}?",
    "Ride {1} at {0}. Where next?",
    "Where next? Take {1} from {0}.",
    "I am at {0}. I board {1}. Where do I get off?",
    "If I leave {0} on line {1}, what is my destination?")
from wayfarer_shift import schedule,N


def request(text,p,t):
    return text.format(c.LETTERS[p],c.LETTERS[t].lower())


def turns(ids,pattern,panel):
    return [(0,1,*ids(request(pattern,p,t)),3,2)for p,t,_ in c.seats()[panel]]


def make(ids):
    x=[c.pack(ids,i)for i in (0,1)]
    panels=[turns(ids,p,0)for p in PRACTICE]
    width=max(len(q)for panel in panels for q in panel)
    extended=[[[0]*(width-len(q))+list(q) for q in panel]for panel in panels]
    return dict(letters=c.stations(ids),x=x,deck=c.DECK,alphabet="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8",
                varied=extended,forms=N,length=width)


def audits(ids,blob):
    assert len(PRACTICE)==N and len(HELD)==8 and len(set(PRACTICE+HELD))==32
    seen=set()
    for pattern in PRACTICE+HELD:
        for panel in (0,1,2):
            qs=turns(ids,pattern,panel)
            assert len(set(qs))==len(qs)and not seen.intersection(qs)
            seen.update(qs)
            if pattern in c.QUESTIONS:
                width=max(map(len,qs))
                assert [(0,)*(width-len(q))+q for q in qs]==c.pack(ids,panel,c.QUESTIONS.index(pattern))
    assert len(seen)==32*529
    width=blob["length"]
    assert width<=20
    print("deck",c.c.seal(blob),"width",width,"forms",len(PRACTICE),len(HELD),"unique",len(seen))
    for seed in (1,2,3):
        grid=schedule(seed)
        assert len(grid)==2 and all(len(b)==N for b in grid)
        for order in grid:
            assert all(sorted(v)==list(range(N))for v in zip(*order,strict=True))
        for x,y in zip(zip(*grid[0]),zip(*grid[1]),strict=True):
            assert set(x[::2])==set(y[1::2])
        print("seed",seed,c.c.seal(grid))
    return c.c.seal(blob)


if __name__=="__main__":
    import worldschool_balance as b
    assert sys.flags.isolated and not sys.flags.optimize
    ids=b.encoder(Path(sys.argv[1]))
    audits(ids,make(ids))
