"""Practice-only conversations. Labels are text in supervised examples.

These functions never run during model inference. There is no intent
field in an observation, and no template bank consulted at test time.
"""
from random import Random
from desk_words import NAMES,OBJECTS,COLOURS,PLACES,NUM,ANIMALS,GROUPS,case,turns

NOUNS=OBJECTS+["pencil","mug","cape","blanket","leaflet","sock","light","car","lamp","boat","jar","pen","bike"]
SITES=PLACES+["desert","field","harbour","barn","workshop","playground","island","lighthouse"]
WRITERS=NAMES+["Mo","Rachel","Ned","Violet","Alex","Rex","Amy","Jerry","Will","Simon","Sasha","Pat","Robyn"]
INTRO=["","Please, ","For a moment, ","Now, ","Just for this task, ","One thing. ","Before anything else, "]
INSTEAD=["Actually","I need to make a correction","I changed my mind","Sorry","To correct that"]
DONT=["cancel","wait","stop","leave it alone","no change","please don't","not now","just talk about it","no thanks"]
DO=["that's right","yes","please go on","do that","carry on","change it","make it happen","I agree","you may proceed"]


def cap(s):
    return s[:1].upper()+s[1:]


def studies(r,task):
    pick=r.choice
    a,b,c=r.sample(WRITERS,3)
    p,q=r.sample(list(dict.fromkeys(NOUNS)),2)
    x,y,z=r.sample(COLOURS,3)
    t,u=r.sample(ANIMALS,2)
    g,h=r.sample(SITES,2)
    def ask(*choices):
        line=pick(choices)
        return cap(pick(INTRO)+line) if r.random()<.33 else cap(line)
    if task=="resume":
        d=pick([g,h])
        plan=ask(f"next time send the {t} to the {d}.",f"after the break, the {t} will visit the {d}.",
                 f"let's continue our adventure later with the {t} in the {d}.",
                 f"remember to bring our {t} to the {d} when we start again.",
                 f"our next stop with the {t} is the {d}.",f"the {t} should go to the {d} after this scene.",
                 f"in the next chapter have the {t} travel to the {d}.")
        aside=ask(f"a quick interruption. Say {u}.",f"could you repeat {u}?",f"write the word {u}.",
                  f"before that, echo this word. {u}.",f"change of subject. Say {u} and nothing more.")
        final=ask("where will the next scene happen?","continue our tale. Where are we going?",
                  "where did we plan to go?","which place comes next in our plan?",
                  "let's return to our adventure. Name our destination.",f"where was the {t} going?")
        return turns(plan,"Okay.",aside,cap(u)+".",final,"The "+d+".")
    if task in ("change","keep"):
        w=p if task=="change" else q
        tone=z if task=="change" else y
        fact=ask(f"my {x} {p} is beside my {y} {q}.",f"memorise this. The {p} is {x}, the {q} is {y}.",
                 f"keep in mind that I've got a {x} {p} and a {y} {q}.",
                 f"save two colours. I chose {x} for the {p} and {y} for the {q}.")
        edit=ask(f"{pick(INSTEAD)}, make my {p} {z}.",f"replace the {x} with {z} on the {p}.",
                 f"set the {p} to {z} instead.",f"{pick(INSTEAD)}. The {p} is {z} now.")
        query=ask(f"just the colour of the {w}, please.",f"what's the colour of my {w} now?",
                  f"remind me of the {w}'s colour.",f"give me one word for the colour of my {w}.")
        return turns(fact,"I'll remember.",edit,"Okay.",query,cap(tone)+".")
    if task=="condition":
        rule=ask(f"use these rules. A {p} gets {x}. A {q} gets {y}.",
                 f"respond to {p} with {x} and to {q} with {y}.",
                 f"on hearing {p} say {x}, and on hearing {q} say {y}.",
                 f"use {x} as the answer to {p}. Use {y} as the answer to {q}.")
        word,answer=pick([(p,x),(q,y)])
        return turns(rule,"Ready.",cap(word)+".",cap(answer)+".")
    if task in ("order","compare"):
        relation,description,other=(("was taller than","tallest","shortest") if task=="compare"
                                    else ("was here before","first","last"))
        chain=[f"{a} {relation} {b}.",f"{b} {relation} {c}."]
        r.shuffle(chain)
        reverse=r.random()<.32
        k=other if reverse else description
        query=ask(f"which of them was {k}?",f"give just the name of the person who was {k}.",
                  f"who was {k} of the three?",f"name the one who was {k}.")
        return turns(" ".join(chain+[query]),(c if reverse else a)+".")
    if task=="count":
        n=r.randint(1,8)
        value=[p]*n+[q]*r.randint(1,6)
        r.shuffle(value)
        prefix=ask(f"count every {p} in this line.",f"tell me the number of mentions of {p}.",
                   f"what is the count for {p}?",f"how often is {p} here?")
        return turns(prefix+" "+", ".join(value)+".",cap(NUM[n])+".")
    if task=="sum":
        m,n=r.randint(1,9),r.randint(1,9)
        w=pick(["books","flowers","shells","cups","coins","pencils","socks","ribbons","rings","balls"])
        def portion(v):
            return NUM[v]+" "+(w if v!=1 else w[:-1])
        if r.random()<.35:
            return turns(f"I had {portion(m+n)}. I gave {portion(n)} to {a}. "+
                         pick(["How many remain?","How many are mine now?","How many do I still have?"]),
                         cap(NUM[m])+".")
        return turns(f"{a} has {portion(m)}. {b} has {portion(n)}. "+
                     ask(f"count all the {w}.",f"what is their combined number of {w}?",
                         f"if they put them together, how many {w} is that?"),cap(NUM[m+n])+".")
    if task=="echo":
        parts=[x,p,q][:r.randint(1,3)]
        msg=" ".join(parts)
        return turns(ask("echo this","write just this","please copy these words","repeat the following exactly",
                         "give me these words in the same order","type this and nothing else")+": "+msg+".",msg+".")
    if task=="permission":
        stem=ask(f"how would a {x} {p} look?",f"do you like the idea of a {x} {p}?",
                 f"what if we put a {x} {p} there?",f"maybe a {x} {p} in the drawing?",
                 f"I'm considering a {x} {p} for the scene.")
        confirm=r.choice([True,False])
        reply=cap(pick(DO if confirm else DONT))+"."
        return turns(stem,"Should I make the change?",reply,"I'll do it." if confirm else "I'll wait.")
    raise ValueError(task)


def assignments(r):
    """Other requests about one subject, with and without an invitation to act."""
    pick=r.choice
    a,b=r.sample(WRITERS,2)
    p,q=r.sample(OBJECTS,2)
    x,y=r.sample(COLOURS,2)
    g,h=r.sample(SITES,2)
    t,u=r.sample(ANIMALS,2)
    noun=pick(["train","boat","pony","robot","dragon","ship","balloon","bear","owl","goat","kitten"])
    ref=f"the {noun} named {a}"
    task=r.randrange(11)
    if task==0:
        what=pick(["poem","letter","story","report","song","chapter","essay","comic"])
        return turns(pick([f"Let's talk about a {what} for {a}. Don't start. Can you wait?",
                           f"I might ask you to make a {what}. Don't begin until I say so.",
                           f"I'm not ready for the {what} about the {t}. Hold off for now."]),
                     pick(["I'll wait.","Of course. I'll wait.","I'll wait for you to tell me when."]))
    if task==1:
        ask=pick([f"Before writing, ask one question about {ref}.",
                  f"We might write about {ref}. Don't begin. Ask me for a detail.",
                  f"No writing for now. Could you ask a question about {ref}?",
                  f"Ask something about {ref} before making the story."])
        return turns(ask,pick([f"Where is {a} going?",f"What colour is {a}?",f"What happens to {a}?"]))
    if task==2:
        ask=pick([f"I want ideas for a trip with {ref}. List three items I should bring.",
                  f"Name three things I might take on a journey with {ref}.",
                  f"What should I bring on a trip with {ref}? Give three examples."])
        return turns(ask,", ".join(["Water",pick(["a map","food","a hat","an umbrella"])])+
                     " and "+pick(["a warm coat.","a blanket.","a first aid kit."]))
    if task==3:
        return turns(f"Invent a title about {ref} and the {g}. Only the title.",f"{a} and the {cap(g)}")
    if task==4:
        return turns(f"Think up a story about {ref}. Don't write it until I agree.",
                     "Should I start now?",cap(pick(DONT))+".","I'll wait.")
    if task==5:
        return turns(f"Can you help with a scene about {a} and {b}?", "What should happen?",
                     f"{a} finds the {p} in the {g}. What did {a} find?",f"The {p}.",
                     f"No, make that a {q}.","Okay.",f"Tell me what {a} finds now.",f"The {q}.")
    if task==6:
        return turns(f"Which is a colour, {p} or {x}?",cap(x)+".",f"Which is a thing, {p} or {x}?",cap(p)+".")
    if task==7:
        return turns(f"I want to write about {ref}. Can you propose a setting?",
                     f"How about a {g}?",f"Let's use the {h} instead.","Okay.",
                     "Where will it take place?",f"The {h}.")
    if task==8:
        return turns(f"Which animal did I mention, a {t} or a {u}? I said {u}.",cap(u)+".",
                     f"Now say {t} twice.",cap(t)+" "+t+".")
    if task==9:
        return turns(f"Give two ideas about {ref}.",
                     f"1. {a} gets lost near the {g}.\n2. {a} finds a {p} in the {h}.")
    return turns(f"A {t} dropped a {p} by the {g}. What fell?",f"The {p}.",
                 "Who dropped it?",f"The {t}.","Where?",f"By the {g}.")


def lessons():
    r=Random(394901)
    while True:
        f=r.randrange(10)
        task=r.choice(GROUPS)
        if f<3:
            yield "old",r.choice(case(r,task))
        elif f<8:
            yield "varied",studies(r,task)
        else:
            yield "directions",assignments(r)
