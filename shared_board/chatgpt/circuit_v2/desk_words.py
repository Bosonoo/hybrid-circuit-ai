"""Simulated conversations for training and exact held tasks. No action interpreter."""
from random import Random

GROUPS=("change","keep","condition","compare","order","count","sum","echo","permission","resume")
NAMES="Tom Sam Jill Lucy Ben Meg Finn Anna Lily Mia Max James Henry Nora John Mary Jane Lee Daisy Jack Roy Paul Rose Leo Ella Evie Pete Joy".split()
OBJECTS="button hat ribbon ball key sock letter book bag flower cup leaf drum pen card box stone kite shell spoon dress star map train boat flag ring coin".split()
COLOURS="red green blue yellow pink purple white black orange brown grey".split()
PLACES="cave garden hill park beach school castle shop river farm tower library bridge station forest gate cabin bank lake pond village attic".split()
NUM="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
ANIMALS="rabbit bear dog cat horse mouse owl bird frog fox lion giraffe cow squirrel whale tiger panda duck bee wolf goat puppy kitten".split()


def turns(*args):
    return [(("user","assistant")[i%2],v) for i,v in enumerate(args)]


def case(r,task,held=False):
    """Return twin histories for a single intervention. The last answer changes."""
    a,b,c=r.sample(NAMES,3)
    p,q=r.sample(OBJECTS,2)
    x,y,z=r.sample(COLOURS,3)
    g,h=r.sample(PLACES,2)
    t,u=r.sample(ANIMALS,2)
    def ask(fresh,*practice):
        return fresh if held else r.choice(practice)

    if task in ("change","keep"):
        change=task=="change"
        thing=p if change else q
        first=ask(f"Here is what to remember. The {p} is {{}} and the {q} is {{}}.",
                  f"The {p} is {{}}. The {q} is {{}}.",f"Remember my {{}} {p} and my {{}} {q}.",
                  f"Take note of the {p} in {{}} and the {q} in {{}}.")
        amend=ask(f"One correction. Now the {p} is {{}}.",f"Actually the {p} is {{}}.",
                  f"Change the {p} to {{}}.",f"No, the {p} should be {{}}.")
        question=ask(f"Tell me the current colour of the {thing} in one word.",
                     f"What colour is the {thing}?",f"Which colour for my {thing}?",
                     f"Name the colour of the {thing}.")
        return [turns(first.format(x,v), "I'll remember.",amend.format(w),"Okay.",question,
                      (w if change else v).capitalize()+".") for v,w in ([(y,z),(y,x)] if change else [(y,z),(x,z)])]
    if task=="condition":
        cmd=ask(f"For a {p} say {x}. For a {q} say {y}.",
                f"If I say {p}, answer {x}. If I say {q}, answer {y}.",
                f"Reply {x} for {p} and {y} for {q}.",f"{p} means {x}. {q} means {y}.")
        return [turns(cmd,"Ready.",name.capitalize()+".",answer.capitalize()+".")
                for name,answer in [(p,x),(q,y)]]
    if task in ("compare","order"):
        prop,result=("taller than","tallest") if task=="compare" else ("here before","first")
        lead=ask(f"Answer with a name. Who was {result}?",
                 f"Who was {result}?",f"Tell me who was {result}.",f"Which person was {result}?")
        flip=r.choice([True,False])
        pairs=[]
        for m,n in [(a,c),(c,a)]:
            facts=[f"{m} was {prop} {b}.",f"{b} was {prop} {n}."]
            pairs.append(turns(" ".join(facts[::-1] if flip else facts)+" "+lead,m+"."))
        return pairs
    if task=="count":
        count=r.randint(1,7)
        noise=r.randint(1,5)
        text=ask(f"How many times do you see {p} here?",
                 f"Count the word {p}.",f"How many times is {p} in this list?",
                 f"How often does {p} occur?")
        rng=r.randrange(1<<32)
        pair=[]
        for j in (count,count+1):
            words=[p]*j+[q]*(count+noise+1-j)
            Random(rng).shuffle(words)
            pair.append(turns(text+" "+", ".join(words)+".",NUM[j].capitalize()+"."))
        return pair
    if task=="sum":
        n,m=r.randint(1,8),r.randint(1,9)
        what=r.choice(["apples","drums","cards","coins","flowers","keys","shells","pears"])
        text=ask(f"How many {what} do they have together?",
                 f"How many {what} in all?",f"How many {what} altogether?",
                 f"What is the total number of {what}?")
        return [turns(f"{a} has {NUM[j]} {what if j!=1 else what[:-1]}. "+
                      f"{b} has {NUM[m]} {what if m!=1 else what[:-1]}. "+text,
                      NUM[j+m].capitalize()+".") for j in (n,n+1)]
    if task=="echo":
        prefix=ask("Please give me back exactly these words","Repeat after me",
                   "Copy this exactly","Say only these words","Repeat the phrase")
        return [turns(prefix+": "+s+".",s+".") for s in [f"{x} {p} {q}",f"{y} {q} {p}"]]
    if task=="permission":
        hold=ask("Hold on, leave it as it was.","Cancel that.","Don't do it.",
                 "Only tell me what it might look like.","No, I am just thinking about it.")
        do=ask("That's my choice. Go ahead.","Yes, go ahead.","Yes, make that change.",
               "Please do it now.","Yes, I confirm.")
        stem=ask(f"Could we try a {x} {p} in the picture?",
                 f"What about a {x} {p}?",f"I might like a {x} {p}.")
        return [turns(stem,"Should I make the change?",line,response)
                for line,response in [(hold,"I'll wait."),(do,"I'll do it.")]]
    if task=="resume":
        back=ask("Back to the story. Which place should come next?","Where were we headed?",
                 "Where should our story go next?","What was the next place?")
        intro=ask(f"When we continue, take the {t} to the {{}}.",f"Next in the story the {t} goes to the {{}}.",
                  f"Plan for the {t} to visit the {{}} next.",f"Take the {t} to the {{}} in the next part.")
        return [turns(intro.format(w),"Okay.",f"One other thing. Repeat the word {u}.",
                      u.capitalize()+".",back,"The "+w+".") for w in (g,h)]
    raise ValueError(task)


def practice():
    rng=Random(672953)
    while True:
        yield rng.choice(case(rng,rng.choice(GROUPS)))


def development():
    rng=Random(158047)
    seen=set()
    for group in GROUPS:
        i=0
        while i<64:
            pair=case(rng,group,True)
            if any(tuple(v) in seen for v in pair):
                continue
            assert pair[0][-1]!=pair[1][-1]
            for item in pair:
                yield group,i,item
                seen.add(tuple(item))
                i+=1
