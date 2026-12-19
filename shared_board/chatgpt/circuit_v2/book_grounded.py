"""New conversation practice with controlled referents and causality.

Generation only. No role, index, arithmetic operator or answer is supplied to
the policy during use. A new name can be the owner, an object or an animal.
"""
from random import Random
from book_practice import invent,article,turns,cap,NUMBERS,PEOPLE
from book_switch import visits

MAKERS="potter writer mechanic florist farmer builder chef composer artist teacher tailor gardener painter musician carpenter ranger".split()
MADE="carriage doll painting poem statue wagon book kite puppet violin bicycle toy clock plane robot fountain".split()
GEAR="comb key mirror bracelet apron spoon brush pencil diary cup feather hammer parcel coin whistle toolbox".split()
PLURAL="pens eggs tomatoes scarves pins discs rings bottles cakes stones cans bricks cushions balls jars plums chairs spoons pencils plates postcards cookies pears ribbons".split()
RANK="first second third fourth fifth sixth".split()
STATUS=["You can help me by answering this. ","Just one thing. ","Now for a puzzle. ","","",
        "I have another question. ","A small test. ","A quick one. ","Can you do this? ","Okay. "]


def new(r,n):
    pool=[]
    while len(pool)<n:
        word=invent(r) if r.random()<.7 else r.choice(PEOPLE)
        if word not in pool:
            pool.append(word)
    return pool


def roles(r):
    pick=r.choice
    maker=pick(MAKERS)
    work=pick(MADE)
    tool=pick(GEAR)
    a,b=new(r,2)
    p=pick([f"{a} is {article(maker)}",f"The {maker} is called {a}",
            f"I've got {article(maker)} named {a}",f"{a} is the name of the {maker}",
            f"The {maker} goes by {a}",f"Here is {a}, {article(maker)}"])
    q=pick([f"{b} is {article(work)}",f"The {work} is named {b}",
            f"There's {article(work)} called {b}",f"{b} is the name of the {work}",
            f"I call the {work} {b}",f"The {work} is known as {b}"])
    fragments=[p,q]
    r.shuffle(fragments)
    owner=pick([a,"The "+maker])
    carry=pick(["carries","owns","keeps","looks after","has"])
    fragments.append(f"{owner} {carry} {article(tool)}")
    setup=pick(["Think about this. ","For an idea I'm working on, ","A little background. ",
                "In a picture I'm making, ","Here's my story. ",""])
    header=setup+". ".join(fragments)+"."
    if setup.endswith(", "):
        header=setup[:-2]+". "+". ".join(fragments)+"."
    who,name=pick([(maker,a),(work,b)])
    choose_name=pick([f"What's the {who}'s name?",f"What name did I use for the {who}?",
                      f"Which name refers to the {who}?",f"What do I call the {who}?",
                      f"Can you recall what the {who} is called?",f"Name the {who}."])
    suffix=pick([" One word."," Nothing else."," Just give me the name."," Keep it short.",""])
    target=pick([a,"the "+maker])
    own=pick([f"What's the item in the care of {target}?",f"What does {target} have?",
              f"Name the possession of {target}.",f"Which object belongs to {target}?"])
    inquiry=pick([f"Give me one question about the {who}. Use the name.",
                  f"Before you write, ask about the {who} by name.",
                  f"Don't tell the story. I'd like a question about the {who}, by name.",
                  f"Ask one thing about the {who}. Say the name in your question."])
    question=pick([f"How old is {name}?",f"What colour should {name} wear?" if who==maker else f"What colour is {name}?",
                   f"What should happen to {name}?",f"Where is {name} now?"])
    story=pick([f"Write two sentences with both their names and the {tool}.",
                f"Tell me a tiny story about the {work}. Include the {tool} and both names."])
    tale=pick([f"{a} put the {tool} down to get a better look at {b}. There, right on the {work}, was a tiny version of the same {tool}.",
               f"{a} had a dream about the {work} called {b}. In the dream, {b} could only be seen through a hole in the {tool}.",
               f"The {maker} took the {tool} out of a pocket and put it beside {b}. The {work} suddenly seemed much smaller to {a}."])
    tasks=[("role",choose_name+suffix,name+"."),("owned",own+" One word, please.",cap(tool)+"."),
           ("inquire",inquiry,question),("related",story,tale)]
    r.shuffle(tasks)
    count=1 if r.random()<.72 else r.randint(2,4)
    for k,x,y in tasks[:count]:
        yield k,turns(header+" "+x,y)
    if r.random()<.4:
        subs=new(r,3)
        newname=next(v for v in subs if v not in (a,b))
        change=pick([f"Now rename the {who} to {newname}.",
                     f"I changed my mind. The {who} is called {newname} instead."])
        check=pick([maker,work])
        answer=newname if check==who else (a if check==maker else b)
        yield "rename",turns(header+" "+inquiry,question,change,"All right.",
                            f"And what's the name of the {check} now? Just the name.",answer+".")


def sums(r):
    pick=r.choice
    n=r.randint(5,19)
    a,b=new(r,2)
    noun,decoy=r.sample(PLURAL,2)
    digits=r.random()<.58
    fmt=str if digits else NUMBERS.__getitem__
    seq=[pick([f"At first {a} had {fmt(n)} {noun}.",f"{a} has a collection of {fmt(n)} {noun}.",
               f"{a} started out with {fmt(n)} {noun}.",f"{a} owned {fmt(n)} {noun}."])]
    steps=pick([1,1,2,2,3,4])
    work=[]
    for _ in range(steps):
        change=pick([i for i in range(-9,10) if 1<=n+i<=30 and i!=0])
        v=pick(["found","gained","got","was given","bought","received","collected"]) if change>0 else pick(
            ["lost","gave away","dropped","sold","gave up","shared out","discarded"])
        seq.append(f"{a} {v} {fmt(abs(change))} "+pick([noun,"of those "+noun if change<0 else "more"])+".")
        prev=n
        n+=change
        work.append(f"{prev} {'+' if change>0 else '-'} {abs(change)} = {n}.")
    if r.random()<.46:
        seq.insert(r.randrange(1,len(seq)+1),f"{b} counted {fmt(r.randint(1,20))} {decoy}.")
    q=pick([f"How many {noun} does {a} have now?",f"How many {noun} does {a} have left?",
            f"What's the final count for {a}?",f"How many {noun} belong to {a} in the end?"])
    explanation=r.random()<.18
    end=" Show your work." if explanation else pick([""," Give only the number."," One number."," Just the total."])
    answer=(" ".join(work)+" ") if explanation else ""
    return "changes"+str(steps),turns(pick(STATUS)+" ".join(seq+[q])+end,answer+cap(fmt(n))+".")


def sequence(r):
    n=r.choice([3,3,4,4,5,6])
    xs=new(r,n)
    earlier,later,verb=r.choice([("arrived before","arrived after","arrived"),
             ("got there earlier than","got there later than","got there"),
             ("finished before","finished after","finished"),
             ("started earlier than","started later than","started"),
             ("left before","left after","left")])
    s=[f"{a} {earlier} {b}." if r.random()<.5 else f"{b} {later} {a}." for a,b in zip(xs,xs[1:])]
    r.shuffle(s)
    i=r.randrange(n)
    position=r.choice([RANK[i],"last"]) if i==n-1 else RANK[i]
    request=r.choice([f"Who {verb} {position}?",f"Which of them {verb} {position}?",
                      f"Can you say who {verb} {position}?"])
    full=r.random()<.16
    end=" Give the order and then the answer." if full else r.choice([""," Just their name."," One word only."])
    ans=("The order was "+", ".join(xs)+". " if full else "")+xs[i]+"."
    return "rank"+str(n),turns(r.choice(STATUS)+" ".join(s+[request])+end,ans)


def reason(r):
    short=visits()
    while True:
        draw=r.randrange(100)
        if draw<14:
            yield from roles(r)
        elif draw<34:
            yield sums(r)
        elif draw<50:
            yield sequence(r)
        else:
            yield next(short)
