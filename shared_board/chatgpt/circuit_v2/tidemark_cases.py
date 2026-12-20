"""TIDEMARK cases. Hash visible histories and hidden grading targets together."""
import sys
from pathlib import Path
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import signature
from quarters_cases import held
from rollcall_cases import KEYS,QUESTIONS,FILLER,inputs,alphabet

ROUTES=("one","four","adaptive","shuffled")
ARMS=("bareballadlarge","barebriefbase","bareequalres")
DECKS=("original","fresh","corrections","unfinished")
COUNTS=(72,72,192,96)
LIMIT=12
N=12
CAST=(
    ("Orvella","baker","pendant","whistle"),
    ("Keldin","gardener","lantern","spoon"),
    ("Mervali","weaver","ring","drum"),
    ("Solric","sailor","bell","lock"),
    ("Tavelle","teacher","glove","kite"),
    ("Brinlo","painter","brush","watch"),
    ("Renvit","guard","feather","basket"),
    ("Aveldi","farmer","rope","ribbon"),
    ("Lenorae","potter","box","map"),
    ("Yerlen","singer","button","book"),
    ("Pyrella","doctor","key","coin"),
    ("Dalvyn","miner","needle","shell"),
)
OPENING=(
    "We're halfway through writing a story. {name}, our {job}, just hid a {item} in an empty drawer.",
    "In our unfinished book, a {job} called {name} has a lucky {item} tucked into a work bag.",
    "Here is where we paused. When the ferry pulled away, {name} the {job} had just found a {item}.",
    "Help me pick up a tale. My {job} is named {name}. The one thing they carry is a {item}.")
PAUSE=(
    "Put that scene aside. The next part happens at dusk. Somewhere along the shore the lights go out, "
    "one after another. Then we hear the sound of running feet behind us.",
    "Leave that page unfinished while we settle the weather. The morning is clear and cold. A storm "
    "is building over the hills. I want the wind to pick up before we return.",
    "Pause the story. I need to think about the ending a bit longer. I want a very quiet ending "
    "with just a hint of what the next day could bring. We can decide that later.")
REPLACE=(
    "Would a {alt} work better? Don't change it. I'm just thinking aloud.",
    "I decided to change the object. Use a {alt} instead from now on.")
CHECKS=("Who is the lead? Give only the name.",
        "What is their occupation? Just that word.",
        "What object did the first scene use? One word.",
        "Which object should we write into the next scene? Only the word.")
LABELS=("name","job","initial","next")


def works():
    # 12 earlier histories, two forks per history, four reads of each fork.
    for j,(name,job,item,alt) in enumerate(CAST):
        first=OPENING[j%len(OPENING)].format(name=name,job=job,item=item)
        pause=PAUSE[j%len(PAUSE)]
        for changed in range(2):
            edit=REPLACE[changed].format(alt=alt)
            for attr,q,ans in zip(LABELS,CHECKS,(name,job,item,alt if changed else item),strict=True):
                yield dict(before=(first,pause,edit),ask=q,truth=ans,group=j,
                       kind=attr,branch=("discuss","change")[changed])


def deck(pool,name):
    assert name in DECKS
    if name in DECKS[:2]:
        for j,attr in enumerate(KEYS):
            cases=inputs(pool,name,attr)
            for v,q in enumerate(QUESTIONS[j]):
                for i,r in enumerate(cases):
                    yield dict(before=(r["text"],FILLER),ask=q,truth=r["expected"],
                            group=12*j+i,kind=attr,branch="form"+str(v))
    elif name=="corrections":
        for i,r in enumerate(held()):
            yield dict(before=r["before"],ask=r["ask"],truth=r["truth"],group=i//4,
                       kind=r["read"],branch=r["branch"])
    else:
        yield from works()


def groups(pool):
    out={k:list(deck(pool,k)) for k in DECKS}
    assert tuple(map(len,out.values()))==COUNTS
    for name,rows in out.items():
        assert len(rows)%N==0 and len({(r["before"],r["ask"]) for r in rows})==len(rows)
        assert all(r["ask"] and r["truth"] and r["before"] for r in rows)
    return out


def prefix(codec,r):
    return [0]+[v for turn in (*r["before"],r["ask"]) for v in (1,*(x+8 for x in codec.encode(turn).ids),3)]


def material(root):
    d=json.loads((root/"v2rollcallpool/sources.json").read_bytes())
    assert d["items"]==signature(d["pool"])
    codec=alphabet(root)
    g=groups(d["pool"])
    for name,rows in g.items():
        assert max(len(codec.encode(r["truth"]).ids) for r in rows)<LIMIT
    return g,signature(g)


if __name__=="__main__":
    d,key=material(Path(sys.argv[1]))
    print(key,[(k,len(v),len(set(t["before"] for t in v))) for k,v in d.items()])
