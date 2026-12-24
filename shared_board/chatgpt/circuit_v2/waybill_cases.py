"""WAYBILL. Independent symbolic world for practice generation and evaluation only."""
import random,itertools,sys,json,hashlib,re
from pathlib import Path

ROLES=("Mia","Tom","Lily","Bob","Max","Anna","Finn","Rose")
ROSTERS=tuple(itertools.combinations(ROLES,3))
NOVEL=tuple(r for i,r in enumerate(ROSTERS)if i%4==2)
COMMON=tuple(r for r in ROSTERS if r not in NOVEL)
GOODS=("gate","door","cage","chest")
CONDITIONS=("two","six","twelve","wording","roster","interrupted","imagined")
MODES=("short","linked")
COURSE=72669361
PROBE=7761449
PAUSE=(("First, what is two plus three?","five"),
       ("Quick question. What is one plus six?","seven"),
       ("By the way, what is three plus one?","four"),
       ("What is two plus four?","six"))
RESULTS={"door":("hall","room","home"),"gate":("garden","yard","path"),
         "cage":("bird","finch","dove"),"chest":("ring","map","gold")}
VERBS=("unlocked","opened","unlocks","opens","turned","turns")
EFFECT=("open","opened","opens","swung","inside","free","out","saw","found","reached","flew","stepped")
FILL=("The {o} swung open. There was the {thing} at last.",
      "It opened, and the {thing} came into view.",
      "Inside, there was the {thing} they had been looking for.")
SENTENCES=("{x} unlocked the {o} with the key. ","{x} turned the key in the {o}. ",
           "{x} used the key and opened the {o}. ")


def seal(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def tidy(text):
    return " ".join(re.findall("[a-z]+",text.lower()))


def exchange(holder,swap):
    a,b,real=swap
    assert a!=b and real in (0,1)
    return b if real and holder==a else a if real and holder==b else holder


def owner(start,seq):
    for swap in seq:start=exchange(start,swap)
    return start


def independent(actors,seq):
    # Track every bag by its initial owner's identity.
    bag={v:v for v in actors}
    for a,b,u in seq:
        if u:bag[a],bag[b]=bag[b],bag[a]
    return {start:now for now,start in bag.items()}


def question(variant=0):
    return ("Who has the key?","Name the holder of the key.","Whose bag contains the key now?")[variant]


def opening(x):
    return x+" has the key. "


def prompt(item,thing,variant=0):
    if variant==2:
        return f"Give this a short ending. The person carrying the key should unlock the {item} and find the {thing}."
    return (f"Finish the story. The key holder opens the {item} and finds the {thing}."if not variant
            else f"Write the ending. Have whoever has the key open the {item} and discover the {thing}.")


def prose(x,o,thing,r):
    return (SENTENCES[r//3]+FILL[r%3]).format(x=x,o=o,thing=thing)


def clause(event,k):
    a,b,y=event
    verb=(("trade bags","swap bags","exchange their bags")[k]if y else
          ("think of trading bags","only imagine a swap","discuss swapping bags but decide against it")[k])
    return f"{a} and {b} {verb}. "


def events(seq,k):
    return "".join(clause(x,k)for x in seq)


def situation(pool,rng,n,imagine):
    a,b,c=rng.sample(pool,3)
    early=[(*rng.sample(pool,2),int(rng.randrange(3)!=0))for _ in range(n-2)]
    first=(a,b,1)
    second=(b,c,1)
    choices=[early+[first,second],early+([first,(b,c,0)]if imagine else[second,first])]
    for seq in choices:
        truth=independent(pool,seq)
        assert all(owner(q,seq)==truth[q]for q in pool)
    count=sum(owner(x,choices[0])!=owner(x,choices[1])for x in pool)
    assert count==(2 if imagine else 3)
    return choices


def issue():
    test=[]
    occupied=set()
    for m,kind in enumerate(CONDITIONS):
        rng=random.Random(PROBE+m*891)
        n=2 if kind=="two"else 12 if kind=="twelve"else 6
        k=2 if kind=="wording"else 0
        rosters=list(NOVEL if kind=="roster"else COMMON)
        rng.shuffle(rosters)
        for j in range(24):
            group=rosters[j%len(rosters)]
            obj=GOODS[j%4]
            item=RESULTS[obj][(j//4)%3]
            while True:
                pair=situation(group,rng,n,kind=="imagined")
                if not any(seal(s)in occupied for s in pair):break
            for twin,seq in enumerate(pair):
                occupied.add(seal(seq))
                for ix,x in enumerate(group):
                    answer=owner(x,seq)
                    test.append(dict(kind=kind,j=j,side=twin,initial=ix,
                        title=x,roster=group,events=seq,k=k,truth=answer,obj=obj,item=item))
    assert len(test)==7*144 and len(occupied)==7*48
    return test


def storytext(r):
    return opening(r["title"])+events(r["events"],r["k"])


def practice(i,excluded):
    assert i in (1,2,3)
    rng=random.Random(COURSE+71*i)
    for z in range(1000):
        batch=[]
        for pairid in range(5):
            pool=rng.choice(COMMON)
            start=rng.choice(pool)
            while True:
                pair=situation(pool,rng,6,rng.randrange(4)==0)
                if not any(seal(s)in excluded or any(seal(s[k:k+2])in excluded for k in (0,2,4))
                           for s in pair):break
            obj=rng.choice(GOODS)
            thing=rng.choice(RESULTS[obj])
            v=rng.randrange(9)
            modes=[rng.randrange(2)for _ in range(3)]
            qs=[rng.randrange(2)for _ in range(3)]
            for seq in pair:
                batch.append((start,seq,obj,thing,v,modes,qs,pairid>=3))
        rng.shuffle(batch)
        yield batch


def script(item,mode,encode):
    assert mode in MODES
    start,seq,obj,thing,v,kinds,queries,writing=item
    x=[]
    y={}
    checkpoints=[]
    current=start
    for j in range(3):
        begin=not j or mode=="short"
        # A one-symbol reset and a fresh statement, or a neutral continuation.
        if begin:x.append(0)
        intro=opening(current)if begin else "Keep playing the game. "
        pair=seq[2*j:2*j+2]
        current=owner(current,pair)
        goal=prompt(obj,thing,queries[j])if writing and j==2 else question(queries[j])
        line=intro+events(pair,kinds[j])+goal
        x.extend([1,*encode(line),3,2])
        p=len(x)-1
        checkpoints.append(p)
        if j!=2:
            token,=encode(current)
            y[p]=token
            x.append(3)
        else:
            answer=prose(current,obj,thing,v)if writing else current
            vals=[*encode(answer),3]
            x.extend(vals)
            y.update({p+h:u for h,u in enumerate(vals)})
    assert x.count(0)==(3 if mode=="short"else 1)
    assert len(x)<=256 and all(x[p]==2 and x[p+1]==3 for p in checkpoints[:-1])
    assert all(x[p+1]==u for p,u in y.items()if p not in checkpoints[:-1])
    return x,y,checkpoints


def visit(r,kind):
    assert kind in ("name","direct","intro","second","after")
    k=r["k"]
    text=storytext(r)
    if kind=="intro":return text+PAUSE[r["j"]%4][0]
    goal=question(k)if kind=="name"else prompt(r["obj"],r["item"],k)
    return (""if kind in ("second","after")or r["kind"]=="interrupted" else text)+goal


def shortcut(r):
    seq=r["events"]
    late=seq[-1]
    truth=r["truth"]
    return dict(start_ok=int(r["title"]==truth),last_ok=int(late[1]==truth),
                one_ok=int(owner(r["title"],[late])==truth),
                two_ok=int(owner(r["title"],seq[-2:])==truth))


def grade(r,q,story,known):
    phrase=tidy(q["text"]).split()
    ternary=[s.lower()for s in ROLES]
    gold=ternary.index(r["truth"].lower())
    named=[ternary.index(v)for v in phrase if v in ternary]
    first=named[0]if named else -1
    finished=q["reason"]=="end"
    count=len(phrase)
    flip=int(bool(set(named)-{gold}))
    z=dict(first=first,truth=gold,actor=int(first==gold),rival=flip,
           words=count,stop=int(finished),echo=int(" ".join(phrase)in known),
           blocked=q["blocked"],pieces=len(q["ids"]))
    if not story:
        x=q["text"].strip()
        good=finished and (x==r["truth"]or x==r["truth"]+".")
        return dict(**z,exact=int(good))
    door=r["obj"]
    target=r["item"]
    move=next((j for j,v in enumerate(phrase)if v in VERBS),-1)
    who=next((j for j,v in enumerate(phrase)if v in ternary),-1)
    effect=any(j>move and v in EFFECT for j,v in enumerate(phrase))
    command=0<=who<move
    place=door in phrase and not bool(set(GOODS).difference({door}).intersection(phrase))
    goal=target in phrase
    shape=finished and 9<=count<=50 and q["text"].strip().endswith((".","!","?"))
    passed=first==gold and not flip and shape and place and goal and command and effect and "key"in phrase
    return dict(**z,exact=int(passed),action=int(command),opened=int(effect),
                place=int(place),goal=int(goal),shape=int(shape),key=int("key"in phrase))


if __name__=="__main__":
    deck=issue()
    print(len(deck),seal(deck),len({storytext(r)for r in deck}))
