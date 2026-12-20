"""QUARTERS. Four decisions about one account after the same interruption."""
import random
from hashlib import sha256
from pathlib import Path
import itertools
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import digest,signature,store
from rollcall_cases import KEYS,OLD,JOBS,THINGS,alphabet
from satchel_cases import plan as archive

BATCH=8
STEPS=1200
TICKS=160
LIMIT=12
ROUTES=("row","common","four","near")
BRANCHES=("change","discussion","imagined","unrelated")
PLANS=("parent",*ROUTES)
QUERIES={
    "name":("What was the name? Just the name.","Give their name only.","Name?",
            "Tell me the person's name in one word."),
    "job":("What's their job? One word.","Their job, please.","Occupation?",
           "Which occupation did we settle on? Say just the job."),
    "object":("What is the object? One word.","Give the object only.","Item?",
              "Which object should they have? One word only.")}
LEADS=(
    "In my story the {job} called {name} has a {object}.",
    "Our character is {name}. They work as a {job} and keep a {object}.",
    "I'd like a {job} with a {object}. The name is {name}.",
    "Remember the {object}. The person with it is {name}, the {job}.",
    "A {job} has taken a {object} home. This person's name is {name}.",
    "I'm writing about {name}, a {job}. I want them to have a {object}.")
UPDATES={
    "change":("Actually change the {key} to {value}.","Use {value} as the {key} instead.",
              "Correction. The {key} should be {value}.","Make a real change. Replace the {key} with {value}.",
              "I've decided. From now on use {value} for the {key}."),
    "discussion":("Could we discuss {value} for the {key}? Keep the original.",
                  "We talked about the {key} being {value}. Leave it alone.",
                  "I considered {value} as the {key}. No changes.","No edit. We only discussed {value} as the {key}.",
                  "I said we might try {value} for the {key}, but I decided against it."),
    "imagined":("Imagine the {key} were {value}.","Pretend the {key} is {value} for a moment.",
                "Suppose we used {value} as the {key}.","Just imagine using {value} for the {key}.",
                "As a thought experiment only, picture {value} in place of the {key}.")}
BACKDROP=(
    "The day is quite warm now. Rain has passed and the trees are starting to dry off.",
    "An old building has been empty for years. Someone finally moved into it last week.",
    "From high on the hill you can see a road go all the way to the river.",
    "The front door is a bit hard to open. The same thing happened last winter.",
    "There are two birds in the street. They often show up at this time of day.",
    "A row of white houses leads down to the beach. The sea looks lovely in the morning.",
    "I almost forgot to mention the weather. It has been cold here since the beginning of the month.",
    "The village is very quiet at night. There is a soft light in the distance.",
    "The afternoon feels different with the wind coming from the hills. The long grass is moving.",
    "We can leave the windows open while the sun is out. The room is dry and cool.",
    "The last bus came by yesterday. This morning the path through the woods is open again.",
    "On the way back I took a different street and noticed how much the place has changed.")
PRACTICE_JOBS=("driver teacher doctor nurse cook king queen dentist farmer painter "
           "writer singer dancer miner pilot tailor mechanic musician reporter clerk "
           "scientist builder manager poet player judge knight butcher lawyer soldier "
           "leader shopkeeper director magician helper trainer cleaner hunter coach prince "
           "princess detective guard mayor captain preacher keeper shepherd servant printer "
           "firefighter carpenter cashier programmer librarian walker waiter vet student banker "
           "runner dealer performer ranger fisherman swimmer barber photographer secretary mason "
           "host watchman drummer surgeon planner").split()
PRACTICE_ITEMS=("hat lamp box bag cup chair table book stone rope "
           "apple dress coat ball flower pen fan guitar basket cake "
           "boot brush shirt bowl hammer glass picture card knife phone "
           "mouse package letter note coin scarf camera watch sock pan "
           "ticket tree desk wheel doll rug bottle feather star flag "
           "shoe mask fork fish drum toy crown shell horse chain "
           "board can clock blanket train").split()
NEW_JOBS=("plumber jeweller typist sailor potter wrestler scout porter shoemaker cobbler "
           "rider explorer steward conductor diver tutor chemist boxer courier merchant "
           "smith vendor comedian beggar translator broker technician baker florist sculptor "
           "skipper violinist designer artist postman cyclist zoologist tenant bouncer forester "
           "salesman juggler philosopher spy welder referee seaman astronomer shaman electrician "
           "tradesman weaver waitress horseman priest sheriff professor lumberjack dishwasher councillor "
           "stagehand thief athlete glassblower clown lifeguard peasant bodyguard maid operator "
           "jester guide deliveryman midwife butler ropemaker chauffeur songwriter governor").split()
NEW_ITEMS=("tank ladder carpet medal bow jug barrel arrow pearl pipe "
           "kite jar cloak candle balloon purse cape pillow anchor shield "
           "radio comb sack wagon button bat badge bucket diamond broom "
           "cookie belt carrot spoon whistle flute glove plate poster rose "
           "jewel truck napkin pencil suitcase bracelet towel banner lantern pumpkin "
           "magnet jacket envelope teapot wallet sword slipper brick quilt chalk "
           "backpack torch crayon marble telescope turtle stool net bicycle vase "
           "gem hook carton horn compass bolt seed cone postcard helmet "
           "puppy jet cap cable telephone lighter harp ladle pitcher piano "
           "stamp trumpet rock bone skewer ribbon saddle").split()


def unique(values,blocked):
    return tuple(w for w in dict.fromkeys(values) if w not in blocked and w[0] not in "aeiou")


def lists():
    forbidden=set(OLD)|set(JOBS)|set(THINGS)
    forbidden.update(d["expected"] for key in KEYS for d in archive(key))
    names=[x+y+z+w+v for x,y,z,w,v in itertools.product("BDGHJKLMSTVWZ","aeiou","lnrmst","aeiou","ndrk")]
    rng=random.Random(127639)
    rng.shuffle(names)
    train=dict(name=tuple(names[:512]),job=unique(PRACTICE_JOBS,forbidden),
               object=unique(PRACTICE_ITEMS,forbidden))
    unseen=dict(name=tuple(names[512:560]),job=unique(NEW_JOBS,forbidden|set(train["job"])),
                object=unique(NEW_ITEMS,forbidden|set(train["object"])))
    for k in KEYS:
        # Reserve new openings distinct from all names in the matched pool.
        assert min(len(train[k]),len(unseen[k]))>=32,(k,len(train[k]),len(unseen[k]))
        assert not set(train[k])&set(unseen[k]) and not set(train[k]+unseen[k])&forbidden
    return train,unseen


def scene(rng,values,i,held):
    key=KEYS[i%3]
    spare=KEYS[(i+1+i//3%2)%3]
    if held:
        main={k:values[k][(i+8*j)%len(values[k])] for j,k in enumerate(KEYS)}
        substitute=values[key][(i+8*KEYS.index(key)+16)%len(values[key])]
    else:
        main={k:rng.choice(values[k]) for k in KEYS}
        substitute=rng.choice([w for w in values[key] if w!=main[key]])
    assert main[key]!=substitute
    setting=(i//3)%4 if held else rng.randrange(4)
    opening=LEADS[4+i%2 if held else rng.randrange(4)].format(**main)
    background=" ".join(rng.sample(BACKDROP[8:] if held else BACKDROP[:8],2+int(held and setting%2)))
    style=3+int(setting>=2) if held else rng.randrange(3)
    question=3 if held else rng.randrange(3)
    return dict(key=key,other=spare,actual=main,change=substitute,opening=opening,
                background=background,style=style,question=question,delay=setting)


def render(d,branch):
    key=d["key"]
    kind="change" if branch=="unrelated" else branch
    update=UPDATES[kind][d["style"]].format(key=key,value=d["change"])
    read=key if branch!="unrelated" else d["other"]
    ask=QUERIES[read][d["question"]]
    truth=d["change"] if branch=="change" else d["actual"][read]
    first=d["opening"]
    delay=d["delay"]
    extra=d["background"]
    # Alter the position of the intervening paragraph. The two change
    # histories have exactly the same evidence before the question.
    before=(first,extra,update) if delay<2 else (first,update,extra)
    return dict(main=key,read=read,branch=branch,before=before,ask=ask,truth=truth,
                alternative=d["change"],old=d["actual"][read],delay=delay)


def held():
    rng=random.Random(573109)
    _,new=lists()
    for i in range(48):
        data=scene(rng,new,i,True)
        for key in BRANCHES:
            yield render(data,key)


def lessons(seed):
    rng=random.Random(381113+seed)
    train,_=lists()
    for i in range(BATCH*STEPS):
        d=scene(rng,train,rng.randrange(3*32),False)
        yield render(d,rng.choice(BRANCHES))


def encode(codec,text):
    ids=codec.encode(text).ids
    assert codec.decode(ids)==text
    return [j+8 for j in ids]


def history(codec,r):
    return [0]+[k for v in r["before"] for k in (1,*encode(codec,v),3)]


def turn(codec,r):
    return [1,*encode(codec,r["ask"]),3,2]


def example(codec,r):
    q=history(codec,r)+turn(codec,r)
    truth=encode(codec,r["truth"])+[3]
    m=len(q)+len(truth)
    assert len(truth)<=LIMIT
    return q+truth,len(q),m


def exam():
    return signature(list(held()))


def build(root,seed):
    codec=alphabet(root)
    corpus=list(lessons(seed))
    tests=list(held())
    assert len(tests)==192 and len(corpus)==STEPS*BATCH
    tset={r["truth"] for r in tests}
    assert not tset&{r["truth"] for r in corpus}
    assert not {r["ask"] for r in tests}&{r["ask"] for r in corpus}
    assert not {r["before"] for r in tests}&{r["before"] for r in corpus}
    means=[len(encode(codec,r["before"][1+int(r["delay"]>=2)])) for r in tests]
    packed=np.zeros((STEPS*BATCH,TICKS+1),dtype="<u2")
    widths=[]
    for j,r in enumerate(corpus):
        v,t,n=example(codec,r)
        assert n<=TICKS+1,n
        packed[j,:n]=v
        packed[j,t:n]+=4096
        widths.append(n)
    raw=packed.tobytes()
    stamp=dict(seed=seed,batch=BATCH,ticks=TICKS,steps=STEPS,test=exam(),count=len(corpus),
          held=len(tests),values=len(tset),min_delay=min(means),max_delay=max(means),
          widest=max(widths),mean=sum(widths)/len(widths),largest=max(example(codec,r)[2] for r in tests),
          course=signature(corpus),sha256=sha256(raw).hexdigest(),
          alphabet=digest(root/"v2books/edition1/alphabet.json"),code=digest(Path(__file__)))
    folder=root/("v2quartersdata"+str(seed))
    folder.mkdir(exist_ok=True)
    target=folder/"stream.u16"
    if target.exists():
        assert target.read_bytes()==raw
    else:
        with target.open("xb") as f:
            f.write(raw)
    p=folder/"settings.json"
    if p.exists():
        assert json.loads(p.read_bytes())==stamp
    else:
        store(p,stamp)
    print(seed,stamp["course"],stamp["test"],stamp["widest"],stamp["largest"],
          stamp["min_delay"],stamp["max_delay"],flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    for i in (1,2,3):
        build(root,i)
