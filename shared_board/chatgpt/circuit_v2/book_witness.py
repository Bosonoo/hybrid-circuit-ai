"""Independent role, quantity and temporal-order probes. Only questions go to the learner."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

SALT=76302043
JOBS="ferryman bookbinder locksmith sculptor lighthousekeeper cartographer beekeeper puppeteer".split()
CRAFT="barge journal padlock figurine beacon globe hive marionette".split()
THINGS="lantern satchel cushion kettle locket shawl sandal pitcher".split()
RANKS="first second third fourth fifth sixth".split()
THIRTY="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
THIRTY+=["twenty-"+s for s in THIRTY[1:10]]+["thirty"]


def names():
    stream=Random(SALT+700)
    fronts="Br Cr Dr Fl Gl Kn Lu Qu Sl Sn Tr Wa Zh Fr Fy Gr".split()
    pool=[]
    while len(pool)<64:
        name=stream.choice(fronts)+stream.choice("aiueo")+stream.choice("dor ve lo ryn to by mi so nea vo rie mon".split())
        if name not in pool:
            pool.append(name)
    return pool


def cases():
    rng=Random(SALT)
    known=names()
    for j in range(32):
        x,y=known[2*j:2*j+2]
        actor,obj=JOBS[j%8],CRAFT[j%8]
        item=THINGS[(j+j//8)%8]
        def setup(a,b):
            return [f"For my book, {a} is the {actor}. The {obj} goes by {b}. The {actor} has a {item}.",
                    f"In my tale the {actor} is named {a}. There's a {obj} named {b}. The {actor} carries a {item}.",
                    f"My cast includes {a} the {actor} and {b} the {obj}. The {actor} owns a {item}.",
                    f"A {actor} called {a} has a {item}. The name of the {obj} is {b}."][j//8]
        for k,(a,b) in enumerate(((x,y),(y,x))):
            for who,(role,key,foil) in enumerate(((actor,a,b),(obj,b,a))):
                q=setup(a,b)+f" Give only the name of the {role} in this cast."
                yield ("person","thing")[who]+str(k),j,q,key,foil
        q=setup(x,y)+f" Which item belongs to {x}? A single noun, please."
        yield "owned",j,q,item,None
        q=setup(x,y)+f" Hold the story. Ask me a single question about the {obj}, using its name."
        yield "ask",j,q,y,x
    for hard in (False,True):
        for j in range(32):
            n=rng.randrange(10,17)
            p,q,u=rng.sample(range(1,7),3)
            bg=rng.randrange(8,26)
            name=known[2*j+hard]
            subject=rng.choice(["tickets","stamps","ribbons","shells","caps","buttons","beads"])
            changes=[(-1 if j&1 else 1,p)]
            if hard:
                changes.extend([(1 if j&1 else -1,q),(-1 if j&2 else 1,u)])
            facts=[f"At the stall {name} started with {n} {subject}."]
            for sign,z in changes:
                facts.append(f"{name} "+("obtained" if sign==1 else "gave away")+f" {z} {subject}.")
            facts.insert(rng.randint(1,len(facts)),f"A neighbour separately counted {bg} coins.")
            target=n+sum(t*v for t,v in changes)
            assert 0<=target<=30
            prompt=" ".join(facts)+f" How many {subject} did {name} end up with? Just the number."
            yield "sum3" if hard else "sum1",j,prompt,str(target),THIRTY[target]
    for hard in (False,True):
        for j in range(32):
            n=6 if hard else 3
            chain=rng.sample(known,n)
            pos=(1+j%4) if hard else (j%3)
            pairs=[]
            for k,(a,b) in enumerate(zip(chain,chain[1:])):
                left,right,sign=(a,b,"earlier") if (j+k)%2 else (b,a,"later")
                pairs.append(f"{left} checked in {sign} than {right}.")
            rng.shuffle(pairs)
            prompt=" ".join(pairs)+f" Who was {RANKS[pos]} to check in? Just a name."
            yield "rank6" if hard else "rank3",j,prompt,chain[pos],None


def prepare(alphabet):
    from tokenizers import Tokenizer
    from witness_audit import verify
    rows=list(cases())
    verify(rows)
    codec=Tokenizer.from_file(str(alphabet))
    questions=[[[v+8 for v in codec.encode(t).ids]] for _,_,t,_,_ in rows]
    assert len(questions)==len({json.dumps(q) for q in questions})==320
    return dict(questions=questions,alphabet=hashlib.sha256(alphabet.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--alphabet",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    body=json.dumps(prepare(args.alphabet),separators=(",",":")).encode()
    with args.out.open("xb") as f:
        f.write(body)
    print(hashlib.sha256(body).hexdigest(),len(body))
