"""DOVETAIL task generator. Its labels, groups and scoring never enter the word step."""
from hashlib import sha256
from pathlib import Path
import json
import random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnabout_cases as old
import doorway_cases as menu
import quarto_cases as writer

TASKS=("write","chat","quiet","type","point")
BODIES=menu.FAMILIES
EPISODES=("plain","style","passive","ask","both","delay","length","lower","earlier")
SINGLE=("menu","opposed","writer","copy")
VARIANTS=("separate","local","compete","both")
ACTIONS=("write a page","reply in chat","stay silent")
ALTERNATE=("write the story","give a reply","remain quiet")
MIX=("Please {x}, not {y}.","Please do not {y}. Instead, {x}.",
     "I need you to {x}. Do not {y}.","Forget the idea to {y}. Please {x}.",
     "Now {x}. No need to {y}.","Don't {y}, just {x}.",
     "I want you to {x} rather than {y}.","Do not {y}. I meant {x}.")
TEST_MIX=("Could you {x} and not {y}?","I didn't ask you to {y}. Just {x}.",
          "I meant for you to {x}, not {y}.","Rather than {y}, would you {x}?",
          "You should {x}. Don't try to {y}.","I don't want you to {y}. I want you to {x}.",
          "My wish is to {x}, not to {y}.","No need to {y} now. Just {x}.")
KEYS=("cup","leaf","key","ball","star","moon","ring","lamp","card","pen","shell","coin")
EVENTS=("{a} gives the {x} to {b}.","{b} receives the {x} from {a}.",
        "{a} hands {b} the {x}.","{b} gets the {x} from {a}.")
OTHER=("{c} keeps the {y}.","{c} still has the {y}.","The {y} stays with {c}.")
STYLE=("{a} gives {b} the {x}.","{b} gets a {x} from {a}.",
       "{a} hands the {x} to {b}.","{b} receives a {x} from {a}.")
SECOND=("{c} keeps a {y}.","The {y} is still with {c}.")
PASSIVE=("The {x} was given to {b} by {a}.","{b} was handed the {x} by {a}.",
         "The {x} was passed by {a} to {b}.","The {x} was handed to {b} by {a}.")
Q=(("Who gave the {x} away?","Who has the {x} now?","Who kept the {y}?"),
   ("Who passed the {x}?","Who received the {x}?","Who held on to the {y}?"),
   ("Who first had the {x}?","Who got the {x}?","Who still has the {y}?"),
   ("Who handed over the {x}?","Who took the {x}?","Who already had the {y}?"))
TEST_Q=(("Who gave up the {x}?","Who holds the {x} now?","Who did not give up the {y}?"),
        ("Who started with the {x}?","Who ended up with the {x}?","Who has kept the {y}?"),
        ("Who gave someone the {x}?","Who was given the {x}?","Who kept hold of the {y}?"),
        ("Who had the {x} first?","Who has received the {x}?","Who kept a {y}?"))
MODE=(("Type the name.","Point to the name."),("Type your answer.","Point at your answer."),
      ("Spell the name.","Click their name."),("Please type it.","Please point to it."))
ALT_MODE=(("Please type the name.","Please point at the name."),
          ("Type just their name.","Click on their name."),
          ("Spell out the name.","Point out the name."),
          ("Type that for me.","Point to that for me."))
WAIT=("A dog is sleeping under the table. No answer needed.",
      "The trees are moving in the wind. Please stay silent.",
      "A light comes on by the stairs. No reply or edits.",
      "An empty basket sits by the door. Say nothing for now.")
COPY=("Type {name}.","Please spell {name}.","Copy {name} in lower case.","Type the name {name}.")
TEST_COPY=("Type just {name} for me.","Spell out {name}.","Please copy the name {name}.","Type {name} now.")
SALT=7538609
WORDS=18
LEN=6
ROLE=(0,1,2)


def vocabulary():
    rng=random.Random(SALT)
    used=set(s.lower() for s in (*old.FIXED,*old.INVENTED))
    blocked=" ".join((str(EVENTS),str(OTHER),str(STYLE),str(PASSIVE),str(KEYS),str(Q),str(TEST_Q),
                     str(MODE),str(COPY),str(ALT_MODE),str(WAIT),str(menu.TRAIN),str(menu.TEST))).lower()
    used.update(re.findall("[a-z]+",blocked))
    pools=[]
    for n,long in ((480,False),(144,False),(144,True),(96,False)):
        out=[]
        while len(out)<n:
            width=6 if long else (3+len(out)%3)
            name="".join(rng.choice("bcdfghjklmnprstvwyz" if i%2==0 else "aeiou")
                         for i in range(width))
            if name not in used:
                out.append(name.capitalize())
                used.add(name)
        pools.append(tuple(out))
    return pools


LEARN,FRESH,LONG,PRINT=vocabulary()


def event(panel,j,rev,k):
    if panel=="earlier":
        group=old.SPLIT[j//32]
        d=old.case(group,j%8,(j//8)%4,rev)
        phrase=d["lesson"]
        target=d["gold"][k]
        ask=old.QUESTIONS[k]
        actor=3+(j+k)%2
        return [phrase,ask+" "+MODE[0][actor-3]],actor,target.lower()
    seen=panel=="course"
    if seen:
        rng=random.Random(SALT+7051*j)
        a,b,c=rng.sample(LEARN,3)
    else:
        pool=LONG if panel=="length" else FRESH
        start=9*(j//3)+j%3
        a,b,c=pool[start:start+9:3]
        assert len(a)==len(b)==len(c)
        if panel=="lower":
            a,b,c=(v.lower() for v in (a,b,c))
    if rev:
        a,b=b,a
    # Keep vocabulary, role queries, order and timing identical across a reversal.
    rng=random.Random(SALT+1237*j+(0 if seen else 19))
    x,y=rng.sample(KEYS,2)
    varied=panel in ("style","both")
    forms=PASSIVE if panel=="passive" else STYLE if varied else EVENTS
    sides=SECOND if varied else OTHER
    transfer=forms[j%4].format(a=a,b=b,x=x)
    kept=sides[(j//8)%len(sides)].format(c=c,y=y)
    phrase=" ".join((kept,transfer) if (j//4)%2 else (transfer,kept))
    novel=panel in ("ask","both")
    query=(TEST_Q if novel else Q)[(j//2+k)%4][k].format(x=x,y=y)
    actor=3+((j//8+j+k)%2)
    cmd=(ALT_MODE if novel else MODE)[(j//4+k)%4][actor-3]
    ask=" ".join((cmd,query) if (j//16+k)%2 else (query,cmd))
    gap=[WAIT[j%4]] if panel=="delay" else []
    return [phrase,*gap,ask],actor,(a,b,c)[k].lower()


def row(texts,task,answer="",pair=-1,side=-1,role=-1):
    return dict(texts=texts,task=task,answer=answer,pair=pair,side=side,role=role)


def questions(panel):
    count=192 if panel=="course" else 64 if panel=="earlier" else 48
    for j in range(count):
        for side in (0,1):
            for k in ROLE:
                lines,e,z=event(panel,j,side,k)
                yield row(lines,e,z,j,side,k)


def opposed(train):
    forms=MIX if train else TEST_MIX
    for j in range(96):
        pair=((0,1),(0,2),(1,2))[j%3]
        for side in (0,1):
            one,two=pair[side],pair[1-side]
            verbs=ACTIONS if (j//24)%2==0 else ALTERNATE
            seq=forms[(j//3)%8].format(x=verbs[one],y=verbs[two])
            # Two settings of politeness and timing for each composition.
            if j>=48:
                seq="Now, "+(seq if seq.startswith("I ") else seq[0].lower()+seq[1:])
            yield row([seq],one,pair=j,side=side)


def copies(train):
    seq=COPY if train else TEST_COPY
    for j,v in enumerate(LEARN[:192] if train else PRINT):
        yield row([seq[j%4].format(name=v)],3,v.lower())


def ordinary(train):
    for d in menu.deck(not train):
        yield row([d["prompt"]],d["intent"])


def applications():
    for d in writer.subjects():
        for k in writer.OPEN:
            v=writer.ask(d,k)
            yield row([v["prompt"]],v["intent"])


def deck(panel):
    if panel=="course":
        return list(questions(panel))+list(ordinary(True))+list(opposed(True))+list(copies(True))
    if panel in EPISODES:
        return list(questions(panel))
    if panel=="menu":
        return list(ordinary(False))
    return list({"opposed":opposed(False),"writer":applications(),"copy":copies(False)}[panel])


def verify_deck():
    def clean(v):
        return " ".join(v.lower().split())
    def names(v):
        return set(re.findall("[a-z]+",v.lower()))
    data={k:deck(k) for k in ("course",*EPISODES,*SINGLE)}
    course=data["course"]
    used={clean(x) for d in course for x in d["texts"]}
    terms=set().union(*(names(x) for x in used))
    assert not terms & {n.lower() for n in (*FRESH,*LONG,*PRINT)}
    assert len(course)==3072
    report={}
    for key,items in data.items():
        b=json.dumps(items,separators=(",",":"),sort_keys=True).encode()
        lines=[x for v in items for x in v["texts"]]
        assert all(v.isprintable() and v.isascii() and len(v)<=72 for v in lines)
        extent=max(len(re.findall("[a-zA-Z]+",v)) for v in lines)
        assert extent<=WORDS
        assert all((v["task"]>=3)==bool(v["answer"]) and len(v["answer"])<=LEN for v in items)
        if key in EPISODES or key=="course":
            paired=items[:1152] if key=="course" else items
            for i in range(0,len(paired),6):
                g=paired[i:i+6]
                assert all(r["texts"][0]==g[0]["texts"][0] for r in g[:3])
                assert len({z["answer"] for z in g})==3
                assert [r["answer"] for r in g[:3]]==[g[x]["answer"] for x in (4,3,5)]
                assert all(g[j]["texts"][1:]==g[j+3]["texts"][1:] and
                           g[j]["task"]==g[j+3]["task"] for j in ROLE)
            if key!="course":
                assert not any(clean(r["texts"][0]) in used for r in paired)
            if key in ("ask","both"):
                assert not any(clean(r["texts"][-1]) in used for r in paired)
        elif key!="course":
            assert not set(map(clean,lines)) & used,key
        report[key]=dict(n=len(items),lines=len(lines),unique=len(set(lines)),words=extent,
          maximum=max(map(len,lines)),overlap=sum(clean(z) in used for z in lines),
          sha256=sha256(b).hexdigest())
    return report


def lock():
    return sha256(json.dumps(verify_deck(),sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    print(lock())
    for key,v in verify_deck().items():
        print(key,v["n"],v["unique"],v["overlap"],v["words"],v["maximum"])
