"""DUPLEX. Two accounts, one shared question at a time. Answers stay with the examiner."""
import hashlib
import json
import random
import re
from functools import lru_cache

SALT=6317432
UPDATES=768
BATCH=48
LEARN=768
TEST=64
MODES=("plain","scramble","signed")
ARMS=MODES+("cross","off")
SETS=("regular","wording","frame","both","length","brief")
READERS=("local","gru")
GROUPS=("onceballadlarge","barebriefbase","bareequalres")
FIELDS=("name","job","item")
ORDER=("owner","page")
ACTIONS=tuple((s,k) for s in ORDER for k in FIELDS)
PRACTICE=(
    "Jona Davis Remy Lulu Jean Helen Alice Finn Bobby Mila Tim Ellie Todd Cary Mabel Lucia Hugh Rick Amos Nell Walter Beth Harry Luke".split(),
    "baker teacher singer miner farmer guard groom cook sailor pilot writer artist tailor porter mason driver poet runner dancer builder coach doctor nurse waiter soldier".split(),
    "box book pin ball clock shell fork hat stone pen ring flower drum comb stick bowl apple plate coat umbrella bottle wheel bag letter shoe".split())
FRESH=(
    "Kera Nelson Lora Linus Tessa Hiro Rina Benta Oscar Misa Hanna Edgar Nila Ellis Holly Milo Vera Isaac Toby Nellie Alan Otis".split(),
    "barber dentist painter florist diver dealer judge clerk chemist courier ranger weaver cashier lawyer servant captain actor butcher banker editor sculptor".split(),
    "ribbon candle quilt mirror cup sword ladder basket lantern coin helmet canvas knife brush ticket spoon wallet flute pencil pearl".split())
TRAIN=(
    "{n}, a {j}, found a {v}.",
    "{n} the {j} had a {v}.",
    "A {j} called {n} carried a {v}.",
    "A {v} belonged to {n}, a {j}.",
    "The {j} was called {n} and kept a {v}.",
    "Holding a {v} was {n} the {j}.",
    "{n} had a {v} and worked as a {j}.",
    "The {v} was lost by a {j} named {n}.")
UNSEEN=(
    "{n}, the local {j}, has picked up a {v}.",
    "A {j} named {n} arrived with a {v}.",
    "A {v} fell from the pocket of {n} the {j}.",
    "{n} took the {v} to work as a {j}.",
    "Meet {n}. This {j} brought along a {v}.",
    "The {j}, {n}, went out carrying a {v}.",
    "The {v} came from the {j} called {n}.",
    "With a {v} in hand stood a {j} named {n}.")
EXTRA=(
    "In my request for a new adventure, the scene was described this way. ",
    "It was a very long time ago in the days of the old king. ",
    "Here is the opening as it appeared on the first page yesterday. ",
    "At dawn, just before the first train came round the corner, ")
BRIEF=("Write a story. {s}","Here is the idea. {s}","Use this opening. {s}","Write this. {s}")
ROLES=(("name","job","item"),("person","occupation","object"),("name","role","thing"))
SOURCE=(("my request","your draft"),("my message","your story"),
        ("the request I wrote","the draft you wrote"))
FORMS=("What was the {r} in {s}?","Tell me the {r} from {s}.",
       "In {s}, which {r} did it mention?","Which {r} was in {s}? Just one word.")
NEWQ=("One word please. In {s}, what was the {r}?",
      "Give only the {r} that appeared in {s}.",
      "Could you repeat the {r} from {s} alone?",
      "Think back to {s}. Tell me just the {r}.")
FRESH_SOURCE=(("my first request","your actual draft"),("the message I wrote","the story you wrote"),
              ("my original message","your written story"))
PAIRKEYS=tuple("%s_%s"%q for q in ACTIONS)


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def question(idx,j,side,role,new):
    p=(idx+j)%len(ROLES)
    t=(idx//3+j)%len(SOURCE)
    fmt=(NEWQ if new else FORMS)[(idx//9+j)%len(FORMS)]
    return fmt.format(s=(FRESH_SOURCE if new else SOURCE)[t][side],r=ROLES[p][role])


@lru_cache(None)
def build(panel):
    learned=panel=="practice"
    assert learned or panel in SETS
    rng=random.Random(SALT+int(learned))
    bank=PRACTICE if learned else FRESH
    records=[]
    for j in range(LEARN if learned else TEST):
        choices=[rng.sample(sorted(set(col)),2) for col in bank]
        frames=(TRAIN,UNSEEN)[panel in ("frame","both","length")]
        index=j%len(frames)
        qseed=rng.randrange(36)
        confusion=rng.choice((-1,1))
        vals=list(zip(*choices))
        texts=[]
        for u,(n,job,obj) in enumerate(vals):
            s=frames[index].format(n=n,j=job,v=obj)
            if panel=="length":
                s=EXTRA[(j//8)%len(EXTRA)]+s
            texts.append(s)
        asks=[question(qseed,j,o,k,panel in ("wording","both","length"))
              for o in (0,1) for k in (0,1,2)]
        for flipped in (0,1):
            r=flipped
            x,y=texts[r],texts[1-r]
            if panel=="brief" or (learned and (j//8)%4==3):
                x=BRIEF[(j//32)%4].format(s=x)
            records.append(dict(j=j,flip=flipped,owner=x,page=y,asks=asks,
                    targets=list(vals[r]+vals[1-r]),sham=confusion))
    return records


def words(s):
    return re.findall(r"[A-Za-z]+",s)


def check():
    assert set(sum(PRACTICE,[])).isdisjoint(sum(FRESH,[]))
    base=build("practice")
    assert BATCH==4*12 and len(base)==2*LEARN
    known={q for r in base for q in r["asks"]}
    seen={t for r in base for t in (r["owner"],r["page"])}
    for k in SETS:
        panel=build(k)
        assert len(panel)==2*TEST
        assert len(set((r["owner"],r["page"]) for r in panel))==len(panel)
        for a,b in zip(panel[::2],panel[1::2],strict=True):
            assert a["j"]==b["j"] and a["asks"]==b["asks"]
            assert a["targets"]==b["targets"][3:]+b["targets"][:3]
            assert len(set(a["targets"]))==6
            if k!="brief":
                assert a["owner"]==b["page"] and b["owner"]==a["page"]
            for row in (a,b):
                for i,item in enumerate(row["targets"]):
                    assert item in words(row[ORDER[i//3]])
                for q in row["asks"]:
                    if k in ("wording","both","length"):
                        assert q not in known
                    assert not set(words(q)) & set(row["targets"])
                for t in ("owner","page"):
                    assert row[t] not in seen
                    if k!="length":
                        assert len(words(row[t]))<=16
            if k not in ("both","length"):
                assert a["targets"]==build("regular")[2*a["j"]]["targets"]
    return stamp([SALT,UPDATES,BATCH,MODES,ARMS,READERS,[build(p) for p in ("practice",*SETS)]])
