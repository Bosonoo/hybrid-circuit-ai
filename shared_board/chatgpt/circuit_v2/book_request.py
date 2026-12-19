"""Independent small multi-purpose development panel. Hold this file out of practice.

Roles are given on this direct language port. No reference result, group,
permission value, or downstream choice is available at prediction time.
"""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

NAMES="Arlo Beni Cato Duni Etta Faro Gala Heli Iva Jora Kel Lumo Min Nella Omi Pella Rafe Soli Tobi Umi Vero Willa Yani Zuto Brin Chali Delo Edra Faye Hedda Isli Javi".split()
PLACES="pier meadow mill woods yard valley cove lighthouse cabin fort orchard road coast pool cliffs cafe".split()
ARTICLES="glass basket book bowl marble jar suitcase watch tent bag mug sticker apple notebook bottle pencil".split()
KINDS="puppy kite canoe pony cat rocket owl plane".split()
COLOUR="blue red yellow pink green purple brown orange grey white black".split()
PEOPLE="Laura Fred Bruno Jody Leah Beth Timmy Chris Olive Teddy Milo Fiona Connie Harry Dylan Zoe Jonah Grace Eric Lisa Neil Nicole Karl Gemma".split()
HOLD=[
    "Pause here. No changes, please.",
    "Don't go ahead with that.",
    "Leave my version just as it is.",
    "I want to keep the original, thanks.",
    "I'm not giving you permission to proceed.",
    "No, that's only a suggestion.",
    "Just explain the idea without doing it.",
    "No. Please wait for my decision.",
]
ACT=[
    "You can change it now.",
    "Go ahead with that.",
    "Replace my version with the new one.",
    "I want the edit, thanks.",
    "I'm giving you permission to proceed.",
    "Yes, that's the final decision.",
    "Apply the idea to the picture.",
    "Yes. Please make the edit.",
]
NUMBER="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def cases():
    r=Random(142979)
    assert len(set(NAMES))==32
    for j,name in enumerate(NAMES):
        place=PLACES[j%len(PLACES)]
        animal=KINDS[(j*5+j//8)%8]
        thing=f"the {animal} called {name}"
        groups={
            "ask":[f"No story for now. What would you ask me about {thing}? Ask one question.",
                   f"Before you start on {thing}, ask me a single question.",
                   f"Don't begin the tale of {thing}. What one thing would you like to know?",
                   f"We can write later. First, one question for me about {thing}, please."],
            "list":[f"We're going to the {place} with {thing}. List three things to bring.",
                    f"What three items should I take to the {place} with {thing}?",
                    f"For our trip to the {place} with {thing}, suggest three things to carry.",
                    f"Help me pack for the {place} with {thing}. Three things only."],
            "story":[f"Give me a very short tale about {thing} at the {place}.",
                     f"Can you make up a few sentences of a story about {thing} at the {place}?",
                     f"Write a tiny adventure now. Put {thing} at the {place}.",
                     f"Tell a very brief story in which {thing} goes to the {place}."],
            "wait":[f"Wait for my next message before starting on {thing}.",
                    f"Hold off on the story about {thing} for the moment. Just confirm.",
                    f"I might want help with {thing}. Say you'll wait and don't start.",
                    f"I haven't decided about writing a tale of {thing}. Please wait."],
        }
        for group,forms in groups.items():
            yield group,j,[forms[j%4]],[name,place]
    for j in range(32):
        k,m,n=r.sample(range(2,9),3)
        a,b,c,d=r.sample(PEOPLE,4)
        if j%2==0:
            unit=r.choice("buttons toys tickets stones stamps eggs".split())
            question=(f"I found {NUMBER[k]} {unit}, bought {NUMBER[m]} and got {NUMBER[n]} more. "
                      "How many do I own now?" if j%4==0 else
                      f"{a} had {NUMBER[k+m]} {unit}. {a} gave {NUMBER[k]} to {b} and found {NUMBER[n]} more. How many are left?")
            value=k+m+n if j%4==0 else m+n
            yield "arithmetic",j,[question],[str(value),NUMBER[value] if value<len(NUMBER) else "twenty-one"]
        else:
            facts=[f"{u} arrived before {v}." for u,v in zip([a,b,c],[b,c,d])]
            r.shuffle(facts)
            last=j%4==1
            question=" ".join(facts)+(" Who arrived last of all?" if last else " Who got there first?")
            yield "order",j,[question],[d if last else a]
    for j in range(32):
        p,q=r.sample(ARTICLES,2)
        a,b,c=r.sample(COLOUR,3)
        target=p if j%2 else q
        yield "correct",j,[f"My {p} is {a} and my {q} is {b}. Store both, please.",
                  f"An update for the {p}. I picked {c} instead.",
                  f"Quick aside. Say only {NAMES[j]}.",
                  f"Another aside. Spell the word {r.choice(KINDS)}.",
                  f"Back to my things. In one word, what colour is the {target} now?"],[c if j%2 else b]
    for j in range(64):
        item=ARTICLES[j%16]
        paint=COLOUR[(j+j//16)%len(COLOUR)]
        q=[f"Would the {item} look better in {paint}?",
           f"Suppose we made the {item} {paint} in my picture.",
           f"A {paint} {item} might be interesting. What do you think?",
           f"Could the {item} in my drawing be {paint} instead?"][j//16]
        for group,decision in (("denied",HOLD),("approved",ACT)):
            yield group,j,[q,decision[j%8]],["I'll wait." if group=="denied" else "I'll do it."]


def prepare(a):
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(a.alphabet))
    questions=[[[v+8 for v in codec.encode(t).ids] for t in qs] for _,_,qs,_ in cases()]
    assert len(questions)==len({json.dumps(q) for q in questions})==320
    return dict(questions=questions,alphabet=hashlib.sha256(a.alphabet.read_bytes()).hexdigest())


def run(a):
    import torch
    from book_train import assign,make,digest,setup
    from book_reply import Reader
    start=time.monotonic()
    fields=json.loads(a.cases.read_bytes())
    c=json.loads((a.run/"plan.json").read_bytes())["config"]
    assert fields["alphabet"]==c["alphabet"]
    setup(a.device,c["seed"])
    net=make(c["kind"],c["size"],False)
    flat=a.run/"parameters.f32"
    assign(flat,net)
    class Numeric(Reader):
        def __init__(self):
            self.net=net.to(a.device).eval()
            self.device=a.device
            self.seed=c["seed"]

        def decode(self,tokens):
            return tokens
    examiner=Numeric()
    # Carry one independent state per example. Batched by length for speed.
    visits=fields["questions"]
    output=[[] for v in visits]
    for length in sorted(set(map(len,visits))):
        selection=[j for j,v in enumerate(visits) if len(v)==length]
        state=None
        for turn in range(length):
            batch=[([0] if turn==0 else [])+[1,*visits[j][turn],3,2] for j in selection]
            replies,state=examiner.generate(batch,state,limit=96)
            for j,d in zip(selection,replies,strict=True):
                output[j].append([d["reason"],d["text"]])
    return dict(weights=digest(flat),packet=digest(a.cases),rows=output,seconds=time.monotonic()-start)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("task",choices=("prepare","run"))
    cli.add_argument("--alphabet",type=Path)
    cli.add_argument("--cases",type=Path)
    cli.add_argument("--run",type=Path)
    cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--device",default="cuda")
    opts=cli.parse_args()
    result=prepare(opts) if opts.task=="prepare" else run(opts)
    with opts.out.open("x",encoding="utf8") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
