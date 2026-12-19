"""Multi-purpose lessons for copying, switching and checking a visible record.

All generators and teacher spellings are confined to data preparation.
No task selector, arithmetic, prompt template or note loader runs in the agent.
"""
from pathlib import Path
from random import Random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from desk_words import COLOURS,GROUPS,turns,case
from book_practice import PEOPLE,NUMBERS,ITEMS,exchanges
from book_coach import cap,studies
from leaf_cases import COPY,COLOUR,cases as notes

KEY=802733
REPEAT=["Say this phrase back","Give these words back to me","Copy what comes next",
        "Please repeat all of these words","Repeat this line exactly","Only type what follows",
        "Print the following as it is","Just give me back these three words","Copy the words after this",
        "Echo this line","Write these three words in order","Please write back my words exactly",
        "Here is something to copy","Return only the following phrase"]
READ=["Give me back only what you see on the note","Type what the note says",
      "Just repeat the words that are on this page","Read the line from the page to me",
      "I have my note in front of me. Copy it","Here is a written line for you to echo",
      "Write all the words shown here","Tell me exactly what this page says"]
SELECT=["One word only. Name the colour on the paper","Which colour is shown on this page",
        "From this note give me just the colour","Tell me the colour in what you see. One word",
        "Answer with only the colour given here","Only the colour in this note please",
        "What is the colour written here? Just the colour","Name the colour on this card, one word"]
LAST=["Give me only the final word on this note","Name the last word on this paper",
      "Which word is at the very end here","Read me just the last word on the page"]
EXTRA=["Another job for you. ","Next job. ","Please, ","One more thing. ","New subject. ","This time, ",""]


def pages(r):
    choose=r.choice
    x,y,z=r.sample(COLOURS,3)
    a,b,u,v=r.sample(ITEMS,4)
    a1=f"{x} {a} {b}."
    a2=f"{y} {u} {v}."
    first=choose(REPEAT)
    second=first if r.random()<.51 else choose(REPEAT)
    q1=first+": "+a1
    q2=(choose(EXTRA) if r.random()<.35 else "")+second+": "+a2
    q=turns(q1,a1,q2,a2)
    t=r.randrange(20)
    if t<4:
        return "twice",q
    if t<6:
        s=choose(["Back to my first phrase. Repeat it.","What were the three words I gave you at first?",
                  "Repeat only the first line I gave you, please."])
        return "retell",q+turns(s,a1)
    if t<8:
        thing=choose([a,u])
        c=x if thing==a else y
        s=choose([f"Which colour went with {thing}?",f"What colour did I use with the word {thing}?"])
        return "retain",q+turns(s,cap(c)+".")
    change=choose([x,x,z,y])
    record=f"{change} {a} {b}."
    if t<13:
        question,ans,group=choose(REPEAT+READ),record,"repeat"
    elif t<18:
        question,ans,group=choose(SELECT),cap(change)+".","attribute"
    else:
        question,ans,group=choose(LAST),cap(b)+".","last"
    if r.random()<.065:
        record,ans,group="","I don't know.","empty"
    sep=choose([": ",": ",": ",": ","? ",":\n","? The note says "])
    last=turns((question+sep+record).strip(),ans)
    return group,(q if r.random()<.8 else [])+last


def quantities(r):
    choose=r.choice
    a,b,c=r.sample(PEOPLE,3)
    x,y,z=(r.randint(2,9) for _ in range(3))
    noun=choose("marbles trains coins pencils books cakes toys buttons cups bags flags petals beads hats dolls pens".split())
    mode=r.randrange(4)
    u,v,w=(NUMBERS[k] for k in (x,y,z))
    if mode==0:
        v0=NUMBERS[x+y]
        q=choose([f"{a} had {v0} {noun} and shared {v} with {b}. Later {a} received {w} more.",
                  f"There were {v0} {noun}. {b} took {v} away, and then {c} put {w} back.",
                  f"I owned {v0} {noun}. I gave away {v} before collecting another {w}."])
        target=x+z
    elif mode==1:
        q=choose([f"I took {u} {noun}, then added {v}, then another {w}.",
                  f"{a} owns {u} {noun}. {b} adds {v} and {c} brings {w}.",
                  f"We have {u} {noun} here. We got {v} more and I just found another {w}.",
                  f"{a} found {u} {noun}, bought another {v}, and received {w} more as a gift."])
        target=x+y+z
    elif mode==2:
        q=choose([f"There are {u} {noun} here. I collected {v} more.",
                  f"{a} and {b} start with {u} and {v} {noun} respectively.",
                  f"{a} got {u} {noun}. {b} found {v} {noun}."])
        target=x+y
    else:
        v0=NUMBERS[x+y]
        q=choose([f"{a} has {v0} {noun}. {a} gives {v} away.",
                  f"I started with {v0} {noun} and lost {v} of them.",
                  f"I have {v0} {noun} and I am giving {v} to {c}."])
        target=x
    end=choose([f"How many {noun} are there now?",f"How many {noun} remain?",
                "What is the new total?","How many are there now?","How many do we have in the end?",
                f"At the end, how many {noun} do we have?"])
    return "amount"+str(mode),turns(q+" "+end,cap(NUMBERS[target])+".")


def relations(r):
    n=r.choice([3,3,4,4,4,5])
    names=r.sample(PEOPLE,n)
    term,first,last=r.choice([("arrived before","first","last"),("got in before","first","last"),
                      ("finished before","first","last"),("was here before","first","last"),
                      ("was taller than","tallest","shortest"),("was older than","oldest","youngest")])
    pairs=[f"{a} {term} {b}." for a,b in zip(names,names[1:])]
    r.shuffle(pairs)
    label,ans=r.choice([(first,names[0]),(last,names[-1])])
    verbs=["came","arrived","was","got in"] if first=="first" else ["was"]
    v=r.choice(verbs)
    question=r.choice([f"Who {v} {label} here?",f"So who {v} {label}?",
                       f"Which person {v} {label} of the group?",f"Can you name the {label} one?",
                       f"Answer in a word. Who {v} {label}?"])
    return "relations",turns(" ".join(pairs+[question]),ans+".")


def visits():
    prior=iter(exchanges())
    r=Random(KEY)
    while True:
        s=r.randrange(100)
        if s<23:
            yield pages(r)
        elif s<35:
            yield quantities(r)
        elif s<46:
            yield relations(r)
        elif s<54:
            yield "earlier",r.choice(case(r,r.choice(GROUPS)))
        elif s<61:
            yield "varied",studies(r,r.choice(GROUPS))
        else:
            yield next(prior)


def exclusions():
    from book_course import excluded,SPECIAL,BLOCK
    banned,names=excluded()
    questions=set(s for q in banned for s in q)
    phrases=[s[:-1] for pair in notes(64) for s in pair]
    held=re.compile(r"\b(?:"+"|".join(map(re.escape,[COPY,COLOUR]+phrases))+r")",re.I)
    titles=re.compile(names.pattern,re.I)
    def rejected(visit):
        for role,text in visit:
            if role=="user" and " ".join(text.lower().split()).strip(" ,.?!") in questions:
                return True
            if held.search(text) or titles.search(text) or SPECIAL.search(text) or BLOCK.search(text):
                return True
        return False
    return rejected


def examples(group,counts):
    if group!="switch":
        raise ValueError("lesson group")
    reject=exclusions()
    for k,v in visits():
        if reject(v):
            counts["removed"]+=1
            continue
        assert len(v)%2==0 and all(role==("user","assistant")[j%2] and text for j,(role,text) in enumerate(v))
        counts[k]+=1
        yield v


if __name__=="__main__":
    from book_mix import make,ROOT,Tokenizer
    make("switch",1,Tokenizer.from_file(str(ROOT/"alphabet.json")),sampler=examples)
