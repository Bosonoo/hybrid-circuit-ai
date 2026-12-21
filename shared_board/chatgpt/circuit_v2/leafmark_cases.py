"""LEAFMARK. Toy pages for training and transfer, never original manuscripts."""
from random import Random
from notepad_cases import sig,fresh

SEED=8179483
LESSONS=1536
TESTS=12
ARMS=("true","exchange")
PROMPTS=("Please write a tale about {a}, a {b} with a {c}.",
    "Write a long tale. {a} the {b} lost a {c}.",
    "My story should feature {a} and a missing {c}.",
    "A new story please. {a} is a {b} who owns a {c}.",
    "Write about {a} the {b} and a lost {c}.")
PAGES=("Once upon a time, there lived a {b} named {n}. {n} had a {c}.",
    "{n} was a {b}. It was a quiet day when the {c} went missing.",
    "There was once a {b} called {n}. One day {n} found a {c}.",
    "Long ago, {n} lived by a small lake. {n} worked as a {b}. {n} met {m}.",
    "In a little house lived {n} the {b}, with a {c}.",
    "Once, a {b} named {n} took a {c} along. A friend called {m} saw {n}.",
    "The tale of {n}. It all started when {n} walked into the woods and met {m}.",
    "One afternoon {n} returned. A {c} was gone. Who could have taken it?")
FOLLOW=(" The sun came up over the hills. Now {n} could see.",
    " That morning, a boy came by and asked about the missing {c}.",
    " The next day {n} decided to search near the boats.", " It was very strange.",
    " There were several other people in the town who were willing to help.",
    " The {b} picked up a stick and tapped on the ground. No sound came.")
EXAMPLES={
    "owner":("What was the name I gave in my first request?",
        "Whose story did I originally ask you to write? Only the name.",
        "Tell me my original name for the character.",
        "Who did I pick in my request? Name only.",
        "Who was my original character? Just a name."),
    "file":("Who is in the opening? Just a name.",
        "Tell me which name is on this page.",
        "What is the name of the character in the written story?",
        "Whose name is printed on the page? Name only.",
        "Give the name in this file, please."),
    "line":("Continue the tale as written with a single sentence.",
        "Use the character in this file to write the next sentence.",
        "Keep writing from that opening. One more sentence please.",
        "Please continue the story on the page.",
        "Write one more line about the character as printed."),
    "usual":("What is the job?", "Say hello.", "Which item was lost in this story?",
        "Reply with just OK.", "Thank you.", "Keep quiet.", "Give me an idea.",
        "Who was at the door?", "What colour is the little house?")}
HELD=(("owner","What was the name in my original story request?",24),
    ("file","Who features on this page? Just the printed name.",24),
    ("line","Continue as printed with one more sentence about this character.",96),
    ("usual","Please only say OK for now.",24))
JOBS=("pilot","potter","farmer","miller","painter","singer","weaver","teacher")
THINGS=("basket","clock","cup","rope","lamp","hat","book","kite")
KEYS=("owner","owner","file","file","line","line","usual","usual")


def freeze():
    g=Random(SEED)
    pool=[a.title() for a in fresh(80000)[70000:]]
    job=set("Velrin Suvell Penlya Tovek Darven Linden Morvik Jexen".split())
    assert not set(pool)&job
    lessons=[]
    people=iter(pool)
    for j in range(LESSONS):
        a,r,m=(next(people) for _ in range(3))
        n=a if g.random()<.38 else r
        info=dict(a=a,n=n,m=m,b=g.choice(JOBS),c=g.choice(THINGS))
        prompt=g.choice(PROMPTS).format(**info)
        style=g.choice(PAGES)
        extra="".join(g.choices(FOLLOW,k=g.randrange(4)))
        page=(style+extra).format(**info)[:288] if g.random()>.08 else ""
        key=KEYS[j%len(KEYS)]
        question=g.choice(EXAMPLES[key])
        active=key=="owner" or (key!="usual" and bool(page))
        word=(a if key=="owner" else n) if active else ""
        lessons.append((prompt,page,question,word,int(active),int(key!="line" and active)))
    g.shuffle(lessons)
    # An involution independent of both the lettering and the question.
    altered=[(p,lessons[j^1][1],q,n,use,stop) for j,(p,_,q,n,use,stop) in enumerate(lessons)]
    transfer=[]
    for j in range(TESTS):
        a=next(people)
        r=next(people)
        while len(r)!=len(a):
            r=next(people)
        prompt=f"I'd like a long story about {a}, a dancer missing a scarf."
        text=("Years ago, a dancer named {n} set off for the coast. "
              "A train whistled. But where was the scarf? {n} stopped by the station.")
        transfer.append(dict(i=j,a=a,r=r,prompt=prompt,own=text.format(n=a),altered=text.format(n=r)))
    for x,y in zip(lessons,altered):
        assert x[:1]+x[2:]==y[:1]+y[2:]
        assert all(len(s)<=72 for s in (x[0],x[2]))
    for d in transfer:
        assert d["own"].replace(d["a"],d["r"])==d["altered"]
        assert not any(d[k] in s for k in ("a","r") for _,s,_ in HELD)
    assert not {x[2] for x in lessons}&{q for _,q,_ in HELD}
    return dict(true=lessons,exchange=altered),transfer,sig([lessons,altered,transfer,HELD])
