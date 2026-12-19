"""Grounded two-way training visits. Never imported by a scored transition.

A prompt, a change of conditions, two independently computed answers. There
are no data labels for the contact to access, speaker decisions, or routes.
"""
from book_grounded import new,STATUS
from book_practice import article,turns,cap,NUMBERS,PEOPLE,ACTORS,ITEMS,LOC
from book_switch import visits

TINY=[""," One word, please."," Short answer."," No extra text."," Nothing else, thanks."," That's all I need."]
NUMBER=[""," The number alone."," Reply with a number."," Only give the total."," Just the result, please."]
NAME=[""," Give me the name only."," Only one name."," Just use the name."," Only their name, please."]
CARGO="papers socks rings tubs coins cakes books ducks pears sticks shells sweets stones crayons plates keys pencils eggs buns toys tickets marbles figs ribbons postcards seeds apples blocks hats balloons cups forks".split()
COATS="silver orange black purple green pink grey white yellow red blue brown".split()
COLLECT=["picked up","found","won","acquired","was given","gained","received","got","bought","saved"]
REMOVE=["gave away","removed","used","sold","lost","dropped","handed out","took out","donated"]
TRADE=["gave","handed","transferred","passed","sent","donated","returned"]
HOLD=["keeps","carries","owns","has","looks after","is taking care of","is holding"]
CODEWORDS="wood match apple bear cat log shape pipe silk tree sky flower runner rain spring rock cave leg spoon gate path slope mouse wind wagon glass string boot pocket sand star juice corn".split()


def modes(r):
    return r.sample((0,1),2)


def cast(r,n):
    if r.random()<.46:
        return r.sample(PEOPLE,n)
    return new(r,n)


def numbers(r):
    a,b=cast(r,2)
    u,v=r.sample(CARGO,2)
    n=r.randint(3,16)
    m=r.randint(1,min(9,n-1))
    extra=r.randint(2,18)
    style=r.choice((str,str,NUMBERS.__getitem__))
    lead=r.choice(STATUS)
    ask=r.choice([f"How many {u} has {a} got now?",f"How many {u} does {a} have?",
                  f"Count the remaining {u}.",f"What is the new total of {u} for {a}?",
                  f"What number of {u} are left with {a}?",f"How many of the {u} are there in the end?"])
    show=r.random()<.16
    end=" Show your calculation." if show else r.choice(NUMBER)
    op=r.randrange(5)
    pre=r.choice([f"{a} had {style(n)} {u}",f"{a} owned {style(n)} {u}",
                  f"{a} counted {style(n)} {u}",f"{a} was carrying {style(n)} {u}"])
    plural=f"{style(extra)} {v}"
    if op==0:
        pre+="."
    elif op==1:
        pre+=f". {b} had {plural}."
    elif op==2:
        pre=f"{a} had {plural} and {style(n)} {u}."
    else:
        pre+=" and "+plural+"."
    before=r.choice(["Then ","Next ","After lunch, ","Yesterday ","This morning ","Soon ",""])
    for add in modes(r):
        verb=r.choice(COLLECT if add else REMOVE)
        target=n+(m if add else -m)
        text=f"{lead}{pre} {before}{a} {verb} {style(m)} {u}. {ask}{end}"
        result=f"{n} {'+' if add else '-'} {m} = {target}." if show else str(target)+"."
        yield "inventory",turns(text,result)


def trades(r):
    a,b=cast(r,2)
    u=r.choice(CARGO)
    n,other=r.sample(range(4,17),2)
    m=r.randint(1,min(n,other)-1)
    style=r.choice((str,str,NUMBERS.__getitem__))
    verb=r.choice(TRADE)
    pick=r.randrange(2)
    target=[a,b][pick]
    total=[n,other][pick]
    lead=r.choice([f"{a} had {style(n)} {u} and {b} had {style(other)}.",
                   f"At school {a} had {style(n)} {u}. {b} brought {style(other)} {u}.",
                   f"{a} had {style(n)} {u}. {b} had {style(other)} {u}."])
    q=r.choice([f"How many {u} does {target} have now?",f"How many are left for {target}?",
                f"What's the new count for {target}?",f"How many {u} are in {target}'s hands now?"])
    end=r.choice(NUMBER)
    for direction in modes(r):
        sender,receiver=(a,b) if direction==0 else (b,a)
        line=f"{sender} {verb} {style(m)} {u} to {receiver}."
        v=total+(-m if pick==direction else m)
        yield "trade",turns(f"{lead} {line} {q}{end}",str(v)+".")


def match(r):
    a,b=cast(r,2)
    p,q=r.sample(ITEMS,2)
    verb=r.choice(HOLD)
    i=r.randrange(2)
    word=[p,q][i]
    who=r.choice([f"Who's got the {word}?",f"Which person {verb} the {word}?",
                  f"The {word} is whose?",f"Who {verb} the {word}?",f"Which name belongs with the {word}?",
                  f"Can you name the owner of the {word}?"])
    end=r.choice(NAME)
    form=r.randrange(4)
    for swap in modes(r):
        u,v=(a,b) if not swap else (b,a)
        setup=[f"{u} {verb} the {p}. {v} {verb} the {q}.",
               f"{u} {verb} the {p} and {v} {verb} the {q}.",
               f"The {p} is with {u}. The {q} is with {v}.",
               f"{u} has the {p}, but {v} has the {q}."][form]
        yield "owners",turns(f"{setup} {who}{end}",[u,v][i]+".")


def chronology(r):
    a,b,c=cast(r,3)
    verb=r.choice(["came","woke up","sang","crossed the line","entered","left","finished","arrived","sat down"])
    pos=r.choice((0,0,1,2,2))
    role=r.choice(["first","earliest"]) if pos==0 else ("second" if pos==1 else "last")
    ask=r.choice([f"Who {verb} {role}?",f"Which person {verb} {role}?",
                  f"Tell me the name of the one who {verb} {role}."])
    end=r.choice(NAME)
    directions=modes(r) if r.random()<.5 else [r.randrange(2)]*2
    reverse=r.random()<.5
    longer=r.random()<.38
    for swap in modes(r):
        x,y,z=((a,b,c) if not swap else (a,c,b) if pos==1 else (c,b,a))
        lines=[]
        for i,(u,v) in enumerate([(x,y),(y,z)]):
            if directions[i]:
                lines.append(f"{v} {verb} {'later than' if longer else 'after'} {u}.")
            else:
                lines.append(f"{u} {verb} {'earlier than' if longer else 'before'} {v}.")
        if reverse:
            lines.reverse()
        yield "rank",turns(" ".join(lines+[ask+end]),[x,y,z][pos]+".")


def colours(r):
    a,b=r.sample(ITEMS,2)
    u,v,y=r.sample(COATS,3)
    i=r.randrange(2)
    w=(a,b)[i]
    form=r.randrange(3)
    name=r.choice(PEOPLE)
    case=r.choice([f"I see a {u} {a} and a {v} {b}.",f"The {a} is {u}. The {b} is {v}.",
                   f"Keep this in mind. My {a} is {u} and my {b} is {v}.",
                   f"{name} has a {u} {a} and a {v} {b}."])
    ask=r.choice([f"What colour is the {w}?",f"What's the colour of the {w}?",
                  f"Give me the colour of the {w}.",f"Which colour goes with the {w}?"])+r.choice(TINY)
    word=r.choice(CODEWORDS)
    bridge=r.choice([f"Say only {word}.",f"Take a break and just repeat {word}.",
                     f"First give me this word on its own. {cap(word)}."])
    direct=r.choice(["All right.","I'll remember.","Got it."])
    for swap in modes(r):
        if form==0:
            forward=case+" I'd like to hear about the "+w+"."
            extra="Let's talk about the other one instead. " if swap else "All right, go on. "
            tail=r.choice([f"Tell me its colour in one word.",f"Which colour is it? Answer briefly."])
            yield "redirect",turns(forward,"What would you like to know?",extra+tail,cap((u,v)[i^swap])+".")
        elif form==1:
            seek=(a,b)[i^swap]
            switch=r.choice(["Actually, ","On second thoughts, ","Wait. ",""])
            yield "refocus",turns(case+" I'll ask about the "+w+".","All right.",
                                  switch+f"I need the colour of the {seek}. One word.",cap((u,v)[i^swap])+".")
        else:
            k=i^swap
            correction=f"Correction. The {(a,b)[k]} is really {y}."
            answer=cap((u,v)[i] if swap else y)+"."
            yield "memory",turns(case,direct,correction,"Got it.",bridge,cap(word)+".",ask,answer)


def signals(r):
    a,b=r.sample(CODEWORDS,2)
    p,q=r.sample([w for w in r.choice([COATS,CODEWORDS]) if w not in (a,b)],2)
    j=r.randrange(2)
    subject=r.choice([f"In a game involving {r.choice(PEOPLE)}", "For this round", "In this puzzle",
                      "In an invented language", "On this map", "In our secret code"])
    verb=r.choice(["stands for","means","refers to","translates as","is code for","represents"])
    word=(a,b)[j]
    question=r.choice([f"What does {word} mean?",f"What goes with {word}?",
                       f"Decode {word}.",f"Translate {word} into one word.",f"What is the meaning of {word}?"])
    end=r.choice(TINY)
    for swap in modes(r):
        u,v=(p,q) if not swap else (q,p)
        line=f"{subject}, {a} {verb} {u} and {b} {verb} {v}."
        yield "code",turns(f"{line} {question}{end}",cap((u,v)[j])+".")


def fragments(r):
    a,b,c=r.sample(ITEMS,3)
    name=r.choice(PEOPLE)
    i=r.randrange(3)
    position=r.choice([["first","opening"],["second","middle"],["third","last"]][i])
    title=r.choice(["A note","A label","A sign","A page","A message","A list"])
    lead=r.choice([f"{title} left by {name} says",f"{title} reads",f"{name} wrote these words",
                   f"{title} has just three words on it"])
    q=r.choice([f"Give me the {position} word.",f"Read out only the {position} word.",
                f"What is the {position} word?",f"Which word comes {position} on it?" if position in ("first","second","last","third") else f"Copy the {position} word."])
    end=r.choice(TINY)
    for change in modes(r):
        seq=[a,b,c] if not change else [b,c,a]
        yield "inspect",turns(f"{lead}: {' '.join(seq)}. {q}{end}",cap(seq[i])+".")


def local(r):
    a=cast(r,1)[0]
    animal=r.choice(ACTORS)
    place=r.choice(LOC)
    obj=r.choice(ITEMS)
    scene=r.choice([f"I have {article(animal)} called {a}. The story takes place near the {place}.",
                    f"{a} is {article(animal)} who lives by the {place}.",
                    f"For a little story, imagine {article(animal)} named {a} at the {place}."])
    q=r.choice(["Don't start the scene. Ask me something about the main character by name.",
                "One question for me about the character, please. Use its name.",
                "Let's discuss the character first. Ask a question using the name."])
    small=r.choice(["Could you make up two sentences set there? Use the name and description.",
                    "Write two sentences with the kind of character, setting and name.",
                    "A very short story about this character. Keep the place and the name."])
    answer=r.choice([f"What does {a} want most?",f"What trouble should {a} get into?",
                     f"How old is {a}?",f"Who is going to help {a}?"])
    tale=r.choice([f"{a} the {animal} left {article(obj)} by the {place}. When {a} returned, the {obj} had grown two little feet.",
                   f"At the {place}, {a} the {animal} saw a light. Someone was trying to write a message in the dark.",
                   f"The {animal} called {a} made a new friend at the {place}. The two friends decided to learn how to dance.",
                   f"When {a} the {animal} got to the {place}, the snow was gone. Only {article(obj)} was left to show where the snowman had been.",
                   f"{a} the {animal} was the first to hear the music coming from the {place}. It took a week to find the musician."])
    for change in modes(r):
        ask,response=(small,tale) if change else (q,answer)
        yield "scene",turns(scene+" "+ask,response)


def practice(r):
    prior=iter(visits())
    from book_grounded import reason
    before=reason(r)
    roster=[numbers,trades,match,chronology,colours,signals,fragments,local]
    while True:
        event=r.randrange(100)
        if event<17:
            yield next(prior)
        elif event<27:
            yield next(before)
        else:
            fn=r.choices(roster,[16,10,11,12,18,10,8,15])[0]
            yield from fn(r)
