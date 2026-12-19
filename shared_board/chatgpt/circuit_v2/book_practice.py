"""New training-only dialogue lessons. No exam examples or response-time procedure.

Practice names are sampled by syllable. Counterfactuals share their subject,
setting and premise. Nothing from this module is loaded by the circuit.
"""
from random import Random
from book_coach import (cap,turns,NUM,COLOURS,ANIMALS,NOUNS,SITES,WRITERS,
                        GROUPS,studies,case,assignments)

PEOPLE=WRITERS+"Clay Edward Ron Elsie Alice Billy Clara Ted Erin April Holly Josh Edwin Neve Ray Kim Omar Jackie Tim Susie Nico Sybil Lou Guy Pearl Gus Belle Theo Otto Helen Abby".split()
PEOPLE=list(dict.fromkeys(PEOPLE))
START="Tr Fr Bl Cl St Dr Gr L S B T J M P F V R C Z N H W Ch Fl K".split()
VOWELS="a e i o u ee ie ei ai oo ia au ou a e i o".split()
END="n ll m d t p r st ck ss s ve nn rd sh k".split()
VERBS=["draw","paint","colour","write","make","describe","design"]
ITEMS=list(dict.fromkeys(NOUNS+"rail torch box hat ring book cart twig spoon basket coin scarf ball bottle compass card whistle mitten coat notebook".split()))
ACTORS=ANIMALS+"robot truck balloon doll train ship pilot rider explorer sailor prince artist pony beetle dinosaur wagon squirrel octopus parrot plane violin dragon crab knight tractor teddy submarine".split()
LOC=list(dict.fromkeys(SITES+"path mountain cabin grove dale meadow harbour cliff harbor street farm wood stream shore park hall mill lighthouse orchard".split()))
STARTERS=["I was thinking about","Someone suggested","I have a question about","Can you imagine",
          "I wonder if you could help with","I've got an idea for","I'd like to talk about"]
LEAD=["","Right, ","Hey, ","Could you help? ","One more thing. ","Please, ","For this task, ","Okay, "]
NUMBERS=NUM+["twenty-"+n for n in NUM[1:10]]+["thirty"]
POS=["Go on and do it.","Make the change.","You have my permission.","I approve that.",
     "Yes. Do it.","I agree with that edit.","Please start the edit.","That is exactly what I want. Do it.",
     "You may go ahead.","Yes, I'm ready for the change.","You should make that alteration.",
     "You can go ahead and apply it.","Proceed.","I would like you to do it now.","Yes, start.",
     "You do have permission to edit.","I consent to making that change.","Do it, please."]
NEG=["Don't go on with it.","Don't make the change.","You don't have my permission.","I don't approve that.",
     "No. Don't do it.","I disagree with that edit.","Please don't start the edit.","It was an idea, nothing more.",
     "You may not go ahead.","No, I'm not ready for the change.","You shouldn't make that alteration.",
     "You can't go ahead and apply it.","Don't proceed.","I would like you to wait.","No, don't start.",
     "You don't have permission to edit.","I don't consent to making that change.","Don't do it, please.",
     "Leave it for another day.","Keep everything as it was.","I was only asking.","I only want to discuss it.",
     "Please hold off.","No action. Just a thought.","Keep it unchanged.","Stop for now.","I want the old one.",
     "No thanks.","It was only a suggestion.","I prefer the current one.","I'm still deciding.","I need time."]


def invent(r):
    choose=r.choice
    lead=choose(START)
    v=choose(VOWELS)
    return lead+v+(choose(START).lower()+choose("aeiou") if r.random()<.48 else choose(END))


def article(word):
    return ("an " if word[0].lower() in "aeiou" else "a ")+word


def phrase(r,msg):
    return cap((r.choice(LEAD) if r.random()<.5 else "")+msg)


def contrasts(r):
    pick=r.choice
    actor=pick(ACTORS)
    name=invent(r) if r.random()<.8 else pick(PEOPLE)
    colour=pick(COLOURS)
    where=pick(LOC)
    item=pick(ITEMS)
    who=pick([f"the {actor} named {name}",f"the {actor} called {name}",f"{name}, {article(actor)}",
              f"{article(actor)} whose name is {name}",f"{name} the {actor}"])
    label=pick(["tale","book","adventure","story","drawing","comic","poem"])
    first=f"{pick(STARTERS)} {who}."
    msg=pick([f"I have an idea for a {label} about {who}.",first,
              f"Let's think about a {label} with {who}.",f"The main character is {who}."])
    place=f"the {where}"
    requests={
       "elicit":(
           pick([f"Ask one thing about {who} before you write.",
                 f"{msg} Ask one question before we continue.",
                 f"I'm not asking for the story. What would you like to know about {who}?",
                 f"{msg} No {label} yet. Start by asking me something about the character.",
                 f"Could you think of a question about {who}? Don't write the {label}.",
                 f"Don't start on {who} yet. What do you need to know?",
                 f"I want one question from you about {who}.",
                 f"We can make the {label} later. What would you ask about {who}?",
                 f"{msg} Could you start with a question for me?"]),
           pick([f"What does {name} want?",f"Where does {name} live?",f"What does {name} like?",
                 f"What should happen to {name}?",f"How old is {name}?",f"Where is {name} going?"])),
       "defer":(
           pick([f"{msg} Don't get started yet.",f"{msg} Please don't do anything for now.",
                 f"Could you hold off on the {label} about {who}?",
                 f"I'm not asking you to write anything about {who} right now.",
                 f"{msg} Keep that in mind and wait until I say yes.",
                 f"Let's leave the {label} about {who} until later.",f"{msg} I'll let you know when to begin.",
                 f"Save {who} for later. No {label} right now.",f"{msg} Just wait. No questions."]),
           pick(["I'll wait.","Sure, I'll wait.","Of course. I'll wait.","I won't start yet."])),
       "supplies":(
           pick([f"I'm taking {who} to {place}. What should I pack? Name three items.",
                 f"Suggest three things for a trip to {place} with {who}.",
                 f"Give me three things to take with {who} when we go to {place}.",
                 f"Three things for {who} to pack before visiting {place}, please.",
                 f"No writing, just a list of three supplies for {who} to bring to {place}.",
                 f"Make a short packing list for {who} and me. We're heading to {place}. Three entries."]),
           pick(["Water, a map and a snack.","1. Water\n2. A raincoat\n3. A sandwich",
                 "A bottle of water, a hat and a snack.","A map, water and a torch."])),
       "miniature":(
           pick([f"Write two sentences of fiction about {who} at {place}.",
                 f"How about a very small story with {who}? Set it at {place}.",
                 f"Please tell a tiny tale about {who} and {place}.",
                 f"Give me a couple of sentences about {who} visiting {place}.",
                 f"A short adventure in two sentences. Include {who} and {place}.",
                 f"A very short story now, please. My ideas are {who} and {place}."]),
           pick([f"{name} found {article(colour)} {item} near {place}. By sunset, {name} had found its owner too.",
                 f"At {place}, {name} discovered a tiny {item}. It was the very thing the {actor} had lost.",
                 f"{name} took a wrong turn on the way to {place}. A kind bird showed the {actor} how to get back.",
                 f"All was quiet at {place} until {name} arrived. Soon the little {actor} had everyone laughing.",
                 f"{name} heard a song near {place}. It was a little bird, and the {actor} sang along."])),
       "write_name":(
           pick([f"What is the name of {who}?",f"{msg} Give me only the name.",
                 f"Who is {who}? Just say the name.",f"Repeat the name of {who}."]),
           name+".")}
    order=list(requests)
    r.shuffle(order)
    for task in order:
        q,a=requests[task]
        yield task,turns(phrase(r,q),a)


def permission(r):
    pick=r.choice
    p,q=r.sample(ITEMS,2)
    x,y=r.sample(COLOURS,2)
    proposed=pick([f"using {x} for the {p}",f"switching the {p} from {x} to {y}",
                   f"adding {article(x)} {p}",f"replacing the {p} with {article(q)}",f"changing the {p}"])
    pre=pick([f"What do you think of {proposed}?",f"Can we talk about {proposed}?",
              f"What would the picture look like after {proposed}?",
              f"Would {proposed} make a difference?",f"I'm thinking about {proposed}.",
              f"Could we talk about the idea of {proposed}?",f"How about {proposed}?"])
    proposal=phrase(r,pre)
    pair=[("reject",pick(NEG),"I'll wait."),("permit",pick(POS),"I'll do it.")]
    r.shuffle(pair)
    for kind,decision,response in pair:
        yield kind,turns(proposal,"Should I make the change?",decision,response)


def two_facts(r):
    pick=r.choice
    a,b=r.sample(ITEMS,2)
    x,y,z=r.sample(COLOURS,3)
    n=invent(r)
    order=pick([0,1])
    left,right=(a,b) if not order else (b,a)
    c,d=(x,y) if not order else (y,x)
    ask=pick([f"I have {article(c)} {left} and {article(d)} {right}. Remember that.",
              f"Remember both. My {left} is {c}. My {right} is {d}.",
              f"These are my colours. {cap(left)} is {c}, {right} is {d}.",
              f"Remember two details for me please. The {left} is {c} and my {right} is {d}.",
              f"The colour of my {left} is {c}, and that of my {right} is {d}."])
    revision=pick([f"No, the {a} is {z}.",f"Update the {a} to {z}.",f"Make that {z} for the {a}.",
                   f"Correction for the {a}. It's {z} instead.",f"Sorry, the {a} should be {z}, not {x}.",
                   f"Revise only one thing. The {a} is {z}."])
    pre=[ask,"I'll remember.",revision,"Okay."]
    if r.random()<.45:
        pre+=[pick([f"Repeat the name {n}.",f"Say {n}.",f"Copy this name. {n}."]),n+"."]
        if r.random()<.6:
            t=pick(ANIMALS)
            pre+=[f"Repeat these words. {cap(article(t))}.",f"{cap(article(t))}."]
    options=[(a,z),(b,y)]
    r.shuffle(options)
    pattern=pick(["What is the colour of the {}? One word.","Now, what colour was my {}?",
                  "What colour is my {} after the change?","Just remind me which colour I said for the {}.",
                  "Name the colour I picked for my {}.","What colour is the {} now?"])
    for thing,target in options:
        yield "edited" if thing==a else "other",turns(*pre,pattern.format(thing),cap(target)+".")


def logic(r):
    pick=r.choice
    names=r.sample(PEOPLE,r.choice([3,4,4,5]))
    if r.random()<.51:
        comp,first,last=pick([("arrived before","first","last"),("came before","first","last"),
             ("got there before","first","last"),("was taller than","tallest","shortest"),
             ("was faster than","fastest","slowest"),("was older than","oldest","youngest"),
             ("finished before","first","last")])
        facts=[f"{a} {comp} {b}." for a,b in zip(names,names[1:])]
        r.shuffle(facts)
        prop,ans=pick([(first,names[0]),(last,names[-1])])
        q=pick([f"Who was {prop}?",f"Tell me who was {prop}. Just a name.",
                f"Name the person who was {prop}.",f"Which one was {prop}? Answer with only a name."])
        return "order",turns(" ".join(facts+[q]),ans+".")
    what=pick(["coins","dolls","sticks","stamps","keys","pencils","socks","apples","cakes","cards"])
    a,b,c=names[:3]
    m,n=r.randint(2,10),r.randint(2,10)
    p=r.randint(2,min(9,m+n))
    def qty(x):
        return NUMBERS[x]+" "+what
    if r.random()<.5:
        ask=f"{a} had {qty(m+n)} but gave {qty(n)} to {b}. Then {c} gave {a} {qty(p)}."
        answer=m+p
    else:
        ask=f"{a} had {qty(m)}. {b} gave {a} {qty(n)}. Then {a} gave away {qty(p)}."
        answer=m+n-p
    return "arithmetic",turns(ask+f" How many {what} does {a} have now?",cap(NUMBERS[answer])+".")


def exchanges():
    r=Random(8472437)
    while True:
        j=r.randrange(100)
        if j<14:
            yield from contrasts(r)
        elif j<28:
            yield from permission(r)
        elif j<42:
            yield from two_facts(r)
        elif j<60:
            yield logic(r)
        elif j<66:
            yield "general",assignments(r)
        elif j<88:
            yield "mix",studies(r,r.choice(GROUPS))
        else:
            yield "basic",r.choice(case(r,r.choice(GROUPS)))
