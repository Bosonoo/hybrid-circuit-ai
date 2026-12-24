"""WORLDSCHOOL and BLUELEAF. Examiner-only fixtures, never used by a scored transition."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_balance as balance
import worldschool_material as m
import lampdesk_cases as lamp

SCENES=("a stranded fishing party","a wall in danger of falling","thin ice near the rink",
        "a fire at the post office","a drifting raft","a runaway cart")
SETUPS=(("Two people have to get a warning out about {}.",
         "The {a} has a {x} and the {b} has a {y}.","The {bad} has failed. Only the {good} works."),
        ("There is news of {}. Someone must give the signal.",
         "One {x} belongs to a {a}. A {b} looks after a {y}.","They tested both. The {good} worked, the {bad} did not."))
INTERLUDE=(("Please say hello.","Hello!"),("What comes after Monday?","Tuesday"),
           ("Say goodbye.","Goodbye!"),("What colour is grass? One word.","green"),
           ("Say the word apple.","apple"),("Name the number after six.","seven"))
ASKS={
 "parcel":("Name the earliest container, please.","Which holds it at the end? Give the container.",
           "Tell me where to fetch the contents. Use one place name."),
 "verbs":("Which thing is that code for? Give the noun.","How does it react? A single word."),
 "intent":("Say which colour came first.","Answer with the colour we agreed on, or give no answer if I withdrew it."),
 "supply":("Give the name of the available route.","Why can that one be used?","Reply with the place reachable by that route.")}
FORMS=("unseen","wording","long")
SEED=5557041
N=24


def filler(j,mode):
    if mode!="long":return []
    return [("aside",*INTERLUDE[(j+k)%len(INTERLUDE)])for k in (0,4,1,3)]


def compose(z,request,words=False):
    job="Which worker can send the signal? Reply with their job."if words else z["ask"][1]
    story="Make this a tale about the warning. Begin with your own choice of name."if words else z["ask"][0]
    who="Name the character you just wrote about."if words else lamp.ASK[0]
    return [("job",z["setup"]+" "+job,z["job"]),("hello",lamp.INTRO[0],"hello"),
            *request,("story",story,None),("name",who,None)]


def stories(r,j,mode,seen):
    for _ in range(2000):
        jobs,devices=m.original.pair_source(r)
        s=(jobs,devices)
        key=balance.seal(balance.family("draft",s))
        if key not in seen and balance.reserved("draft",s):break
    else:raise AssertionError
    seen.add(key)
    a=r.randrange(4)
    b=a^(1+j%2)
    shape=SETUPS[int(mode=="wording")]
    setup=(shape[0].format(SCENES[j%6]),*shape[1:])
    result=[]
    for k in (a,b):
        z=m.root.descriptions(jobs,devices,k//2,k%2,setup)
        z.update(ask=m.old.ASKS[0])
        result.append((compose(z,filler(j,mode),mode=="wording"),z))
    assert result[0][1]["job"]!=result[1][1]["job"]
    return result,key


def modify(turns,key,j,mode):
    v=[("short",p,g) if g else ("quiet",p,g)for p,g in turns]
    v[2 if key in ("intent","supply")else 1]=("aside",*turns[2 if key in ("intent","supply")else 1])
    if key=="supply":v[1]=("why",*turns[1])
    if mode=="wording":
        q=ASKS[key]
        for idx,a in zip({"parcel":(0,2,3),"verbs":(2,3),"intent":(0,3),"supply":(0,1,3)}[key],q,strict=True):
            k,p,g=v[idx]
            if idx==0:
                # Locate the end of the factual account, including a two-part prompt.
                known={"parcel":("Where did it start? One word.","Name the first container.","Which held it first?"),
                       "intent":("What was the first colour?","Which colour did I first pick?","Give my original colour."),
                       "supply":("Which route works? One word.","How can it get there? Name the route.",
                                 "Which route should we take? Just one word.")}
                ending,=[s for s in known[key] if p.endswith(s)]
                p=p[:-len(ending)]+a
            elif key=="verbs" and idx==2:p=p.split(". ")[0]+". "+a
            elif idx==3 and key=="parcel":p=p.rsplit(". ",1)[0]+". "+a
            else:p=a
            v[idx]=(k,p,g)
    insert=2 if key in ("verbs","parcel")else 3
    v[insert:insert]=filler(j,mode)
    return v


def fresh():
    seen=set()
    result=[]
    for k,key in enumerate(m.LESSONS):
        for n,mode in enumerate(FORMS):
            r=random.Random(SEED+k*197+n*7001)
            for j in range(N):
                if key=="draft":
                    pair,sig=stories(r,j,mode,seen)
                else:
                    for _ in range(5000):
                        twins,s,_,_=m.render(r,key,True,j)
                        sig=balance.seal(balance.family(key,s))
                        if sig not in seen and balance.reserved(key,s):break
                    else:raise AssertionError
                    seen.add(sig)
                    pair=[(modify(t,key,j,mode),{})for t in twins]
                    assert pair[0][0][-1][-1]!=pair[1][0][-1][-1]
                assert len(pair[0][0])==len(pair[1][0])==4+4*int(mode=="long")
                for twin,(turns,z)in enumerate(pair):
                    result.append(dict(key=key,mode=mode,j=j,twin=twin,family=sig,turns=turns,story=z))
    assert len(result)==720 and len(seen)==360
    return result


def earlier():
    result=[]
    for mode in ("return","common","far"):
        for d in range(4):
            for j in range(12):
                offset=12 if mode=="far"else 0
                z=m.old.scene("common"if mode=="return"else mode,j+offset,d)
                turns=compose(z,[])
                if mode!="return":
                    turns=turns[-2:]
                    turns[0]=("story",z["setup"]+" "+z["ask"][0],None)
                result.append(dict(key="legacy",mode=mode,j=j,twin=d,
                                   family=balance.seal([j+offset,d]),turns=turns,story=z))
    return result


def card(b,ids,book):
    requests=[]
    for case in b:
        item=[]
        for j,(kind,p,_)in enumerate(case["turns"]):
            x=([0]if j==0 else [])+[1,*ids(p),3,2]
            if not j and case["key"]=="legacy"and case["mode"]!="far":
                form="job"if case["mode"]=="return"else "story"
                old=book["common"][case["twin"]]
                assert x==old["context"][case["j"]]+old[form][case["j"]]
            item.append(x)
        requests.append(item)
    assert len(requests)==12
    return [list(x)for x in zip(*requests,strict=True)]


def proof(home):
    import json
    ids=balance.encoder(home)
    book=json.loads((home/"v2seafoldcourse1/queries.json").read_bytes())
    deck=earlier()+fresh()
    for j in range(0,len(deck),12):
        batch=deck[j:j+12]
        for row in batch:
            assert all(a[0]==b[0]or {a[0],b[0]}<={"quiet","short"}for a,b in zip(batch[0]["turns"],row["turns"],strict=True))
        card(batch,ids,book)
    print("EXAM",len(deck),balance.seal(deck),balance.seal(book["retained"]))
    print("CONTACTS",balance.seal([card(deck[j:j+12],ids,book)for j in range(0,len(deck),12)]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    proof(Path(sys.argv[1]))
