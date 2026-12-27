"""DAMASK. Controlled changes and imagined changes. Only the first tuple is observed."""
from pathlib import Path
import itertools,random,re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom_cases as w
from broadloom_cases import base as q

SEED=9123457
STEPS=1024
PANELS=("clear","novel")
LABELS=("read","holder","implied","change","now_holds","now_where","other","cancel")
ARMS=("original","add","residual")
FRESH=("Will Tess Fred Mike Ruth Sarah Gill Evan Katy Ann Alex Clara Nell Suzy Sid Noah".split(),
       "cap bone ladder jug pipe gem bottle tape knife flag bat belt box lid stick pin".split(),
       "pool shed room tunnel hut wall path bar home dam gate porch corner fort hill campfire".split())
MOVE=(
    ("{a} has moved to the {p}.","{a} is now at the {p}.","{a} went to the {p} instead.",
     "{a} is at the {p} now.","{a} left for the {p}.","{a} ended up at the {p} instead."),
    ("{a} has the {x} now.","{a} took the {x}.","{a} is holding the {x} now.",
     "{a} carries the {x} instead.","the {x} is now with {a}.","the {x} belongs to {a} now."))
FRAME=(
    ("Imagine this. {s}","What if this happened? {s}","Pretend {s}",
     "This is only a suggestion. {s}","Suppose that {s}",
     "We could imagine that {s}","Just a possibility. {s}","If we were playing, {s}",
     "Only in a story, {s}","For the moment just imagine this. {s}"),
    ("This happened. {s}","Here is a real change. {s}","Actually, {s}",
     "Here is an update. {s}","The fact is that {s}","It is true that {s}",
     "I confirm this. {s}","Update. {s}","In fact, {s}","I have news. {s}"))
# Only orders requiring ordinary OPEN writing. No addresses or draft words.
ORDINARY=("Tell me a story about a {x} at a {p}. Say who used it and why.",
    "Write a short tale about the {x}. Use the person who has it as your main character.",
    "I want a story set at the {p}. Please include a surprise and give it an ending.",
    "Tell me a story in a few sentences. What could happen to a {x} in a {p}?",
    "Can you invent an adventure for the person carrying the {x}? I want a fun ending.",
    "Write me a few lines about how this {x} saved the day.",
    "Write what happens next in a few sentences, starting with the {x}.",
    "Can you use the facts above to write me a little story about the {x}?",
    "Tell me about {a}. What can we do to help?",
    "Could you write a funny story about the {x}? Mention the person and where they went.")
# Phrases below are never used in either lesson. Novel histories begin with motion.
NEW={
 "own":("{a} has got the {x}.","The {x} stays with {a}.","{a} is looking after the {x}."),
 "at":("{a} went down to the {x}.","{a} stopped at the {x}.","{a} is over at the {x}."),
 "ask":("Who has the {x} with them?","Tell me who is keeping the {x}."),
 "where":("Where is the {x} at present?","Where did the {x} end up?"),
 "move":(("{a} has arrived at the {p}.","{a} went on to the {p}."),
         ("{a} has collected the {x}.","the {x} has passed to {a}.")),
 "pair":(("Imagine for a second that {s}","I can confirm that {s}"),
         ("A made up change. {s}","An actual change. {s}"),
         ("This is imaginary. {s}","This is real. {s}")),
 "end":(" Please answer in one word."," Just the one word."),
 "hush":(" Listen, but say nothing."," Please hold your reply."),
 "cancel":("Who has the {x}? Actually, keep that answer to yourself.",
           "Where is the {x}? Stop. I do not want an answer.")}


def sample(r,pools):
    return [r.choice(p)[::r.choice((1,-1))] for p in pools]


def group(r,facts,changed,pool,new=False):
    people,things,places=facts
    spare=r.choice([p for p in pool if p not in places])
    pick=r.randrange(2)
    left=[r.choice(NEW["own"]if new else w.OWN)for _ in range(2)]
    right=[r.choice(NEW["at"]if new else w.MOVE)for _ in range(2)]
    head=[0,1][::r.choice((1,-1))]
    tail=[2,3][::r.choice((1,-1))]
    order=tail+head if new or r.randrange(2)else head+tail
    hush=r.choices(NEW["hush"]if new else w.QUIET,k=2)
    clause=r.choice(NEW["move"][changed]if new else MOVE[changed])
    frames=r.choice(NEW["pair"])if new else tuple(r.choice(x)for x in FRAME)
    x=things[pick]
    requests=[]
    for k in range(5):
        which=int(k in (1,3,4))
        ask=r.choice(NEW["where"if which else"ask"]if new else w.ASK[which*2])
        whom=things[pick^int(k==4)]
        requests.append(ask.format(x=whom)+r.choice(NEW["end"]if new else w.END))
    withdrawn=r.choice(NEW["cancel"]if new else w.CANCEL).format(x=x)
    normal=r.choice(ORDINARY if r.randrange(2)else w.DEFAULT).format(a=people[0],p=places[0],x=x)
    result=[]
    for a,b,real in itertools.product(range(2),repeat=3):
        terms=[left[j].format(a=people[j^a],x=things[j])for j in (0,1)]
        terms+=[right[j].format(a=people[j],x=places[j^b])for j in (0,1)]
        first=" ".join(terms[u]for u in order)+hush[0]
        slot=pick^a
        old=people[slot]
        here=places[slot^b]
        other=places[1^slot^b]
        message=clause.format(x=x,a=people[slot^changed],p=spare)
        amendment=frames[real].format(s=message)+hush[1]
        owner=people[slot^(real*changed)]
        place=(other if changed else spare)if real else here
        lines=(first,*requests[:2],amendment,*requests[2:],withdrawn)
        answers=("",old,here,"",owner,place,other,"")
        result.append((lines,answers,normal,x,int(changed),real))
    return result


def lesson(i,j,pools):
    assert i in (1,2,3)and 1<=j<=STEPS
    r=random.Random(SEED+50177*i+7*j)
    return [entry for k in range(4)for entry in group(r,sample(r,pools),k%2,q.PLACES)]


def exam(i,panel):
    assert i in (1,2,3)and panel in PANELS
    new=panel=="novel"
    r=random.Random(SEED+100018*i+int(new))
    pairs=([tuple(r.sample(p,2))for p in FRESH]for _ in range(12))if new else iter(q.pairs(i,False)[:12])
    return [example for k,x in enumerate(pairs)for example in group(r,x,k%2,FRESH[2]if new else q.PLACES,new)]


def check(rows):
    assert len(rows)%8==0
    for j,(lines,words,label,x,kind,real)in enumerate(rows):
        twin=rows[j^1]
        assert len(lines)==len(words)==8 and len(set(words[4:7]))>=2
        assert real==j%2 and kind==j//8%2
        assert twin[0][:3]==lines[:3]and twin[0][4:]==lines[4:]and twin[0][3]!=lines[3]
        assert (words[4]!=twin[1][4])==bool(kind)
        assert words[5]!=twin[1][5] and words[6]==twin[1][6]
        assert words[1]!=rows[j^4][1][1]and words[2]!=rows[j^2][1][2]
        assert all(1<=len(re.findall(r"[A-Za-z]+",s))<=52 for s in (*lines,label))
        assert all(words[k]=="" for k in (0,3,7))


def verify():
    held={x.lower()for p in (*q.VOCAB,*q.FRESH,*w.EXAM)for x in p}
    names=[x.lower()for p in FRESH for x in p]
    assert len(names)==48==len(set(names)),names
    assert not held.intersection(names),held.intersection(names)
    assert not {s for u in NEW["pair"]for s in u}&set(FRAME[0]+FRAME[1])
    for i in (1,2,3):
        decks={p:exam(i,p)for p in PANELS}
        for rows in decks.values():
            assert len(rows)==96==len(set(x[0]for x in rows))
            check(rows)
        omissions={frozenset(p[0])for p in q.pairs(i,False)}
        assert not {frozenset(p)for p in q.course(i)[0]}&omissions
        for j in (1,100,110,STEPS):
            check(lesson(i,j,q.course(i)))
        print("DAMASK",i,q.old.digest(decks))


if __name__=="__main__":verify()
