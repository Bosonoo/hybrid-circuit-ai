"""NORTH. Controlled counterfactual conversations. Only questions are encoded."""
from pathlib import Path
from random import Random
from hashlib import sha256
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

SEED=64838111
NAMES=("Brella Vinda Lerin Ponta Savin Kista Quillan Donza Aveny Norly Heska Phevi Menga Naril Rellin Vancey "
       "Ovan Bardo Wolli Zenro Fernin Milsey Vaska Nemon Jolty Lassa Pilvey Hosin Neffa Clyra Tuva Helwin").split()
TOOLS="hat box cup bag vase stool feather key tray ball brush scarf stamp jacket bead boot coin plate badge sheet mat pin horn jar cart drum ring tap mug pencil bowl lamp".split()
COLOURS="red pink white purple green black blue grey brown orange yellow gold".split()
KINDS="panda robot otter penguin rabbit lizard frog bird".split()
SITES="station garden river pond lane gate fort cafe".split()
PLURAL="cards tiles eggs stamps pebbles letters cups beads bottles books carrots pots".split()
SIGNS="sun hill bed tree rain still rose cat flag gate six coal slow leaf".split()
FAMILIES=("count","transfer","match","order","repair","signal","note","redirect","consent","scene")
DIGIT="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def numeric(n):
    assert 0<=n<len(DIGIT)
    return (str(n),DIGIT[n])


def cases():
    r=Random(SEED)
    for j,a in enumerate(NAMES):
        b,c=r.sample([v for v in NAMES if v!=a],2)
        small,other=r.sample(PLURAL,2)
        x,y,z=r.sample(COLOURS,3)
        p=TOOLS[j]
        q=r.choice([v for v in TOOLS if v!=p])
        n=r.randint(4,11)
        m=r.randint(1,min(n-1,7))
        extra=r.randint(2,12)
        # Each pair is a fresh history. Alternate which condition appears first.
        for k in (0,1):
            f=k^(j%2)
            sign=("used","collected")[f]
            name=small if j%2 else other
            distract=other if j%2 else small
            first=f"{a} started the day with {n} {name} and {extra} {distract}."
            s=f"{first} At noon, {a} {sign} {m} {name}. How many {name} now? Only the answer."
            yield "count",j,k,[s],numeric(n+(-m,m)[f])
        for k in (0,1):
            move=k^((j//2)%2)
            sender,receiver=(a,b) if move==0 else (b,a)
            give=min(2,n-1,extra-1)
            s=(f"{a} has {n} {small}. {b} has {extra} {small}. {sender} hands {give} to {receiver}. "
               f"How many {small} belong to {a} at the end? Just a number.")
            yield "transfer",j,k,[s],numeric(n+(-give,give)[move])
        for k in (0,1):
            u,v=(a,b) if k==0 else (b,a)
            i=(j//4)%2
            s=f"{u} claims the {p} and {v} claims the {q}. Who claims the {(p,q)[i]}? Answer with a name."
            yield "match",j,k,[s],[(u,v)[i]]
        for k in (0,1):
            earlier,later=(a,c) if k==0 else (c,a)
            parts=[f"{b} came in later than {earlier}.",f"{later} came in after {b}."]
            if j%2:
                parts.reverse()
            pick=(j//2)%2
            qs=" ".join(parts)+f" Of these three, who was {('first','last')[pick]} to come in? Just a name."
            yield "order",j,k,[qs],[(earlier,later)[pick]]
        for k in (0,1):
            i=(j//2)%2
            edit=i^k
            ask=(p,q)[i]
            aside=SIGNS[j%len(SIGNS)]
            qs=[f"For later, remember the {p} is {x} and the {q} is {y}.",
                f"I got one wrong. Put {z} against the {(p,q)[edit]} instead.",
                f"A diversion. Say just this single word back to me, {aside}.",
                f"Going back to those two, tell me the colour of the {ask} alone."]
            yield "repair",j,k,qs,[z if i==edit else (x,y)[i],aside]
        s,t=r.sample(SIGNS,2)
        for k in (0,1):
            u,v=(x,y) if k==0 else (y,x)
            i=j%2
            qs=(f"{a} is trying a new code. In this code {s} means {u}, while {t} means {v}. "
                f"{a} sends the signal {(s,t)[i]}. Which colour does that mean? A word.")
            yield "signal",j,k,[qs],[(u,v)[i]]
        for k in (0,1):
            u,v=(p,q) if k==0 else (q,p)
            line=f"Here is a slip of paper for {a}. It reads '{u} {x} {v}'. What is the "
            i=(j//4)%2
            yield "note",j,k,[line+("first","last")[i]+" word on that slip? Nothing else."],[(u,v)[i]]
        for k in (0,1):
            i=(j//2)%2
            pieces=[x,y]
            if i:
                pieces.reverse()
            context=f"The {p} is {x}. The {q} is {y}. I'm going to ask about the {(p,q)[i]}."
            focus=(p,q)[i^k]
            tail=f"A change of plan. I now need just the colour of the {focus}, whatever I said earlier."
            if not k:
                tail=f"Let's stick with the plan. I need just the colour of the {focus}."
            yield "redirect",j,k,[context,tail],[pieces[k]]
        for k in (0,1):
            go=k^(j%2)
            first=f"Before any change, could we talk about a {x} {p} instead of the {y} one?"
            yes=["I've settled on that. Apply the change to the picture now.",
                 "Go ahead with the edit we just discussed, please.",
                 "I want that change made now. That is my decision.",
                 "It's settled. You may make the change now."]
            no=["On second thought, let's leave it alone. Don't apply anything.",
                "Stay with the current picture. Hold off on any changes.",
                "I only wanted to discuss it. You must wait.",
                "That was hypothetical. Nothing should be changed."]
            yield "consent",j,k,[first,(yes if go else no)[j//8]],["go" if go else "wait"]
        for k in (0,1):
            role,place=KINDS[j%8],SITES[(j//4+j)%8]
            setup=f"Our {role}, {a}, lives near the {place}."
            kind=k^((j//2)%2)
            end=("Hold off on writing. Ask me one question about this character by name.",
                 "Use the name, the kind of character and its setting in a little story of two sentences.")[kind]
            yield "scene",j,k,[setup+" "+end],[("ask","tale")[kind],a,role,place]


def build(path):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(path))
    rows=[[[i+8 for i in codec.encode(s).ids] for s in questions] for f,j,k,questions,g in cases()]
    assert len(rows)==640 and all(all(len(a)>0 and max(a)<4096 for a in row) for row in rows)
    assert len({json.dumps(v) for v in rows})==len(rows)
    return dict(questions=rows,alphabet=sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    from book_pack import ROOT
    blob=json.dumps(build(ROOT/"edition1"/"alphabet.json"),separators=(",",":"),sort_keys=True).encode()
    with (ROOT/"north.json").open("xb") as dest:
        dest.write(blob)
    print(len(blob),sha256(blob).hexdigest())
