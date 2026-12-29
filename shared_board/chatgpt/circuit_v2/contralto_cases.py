"""CONTRALTO. Change the rival's reliability and the diversity of clause introductions separately."""
from pathlib import Path
import sys,random,itertools
from functools import lru_cache
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import helmsman_cases as old
import fresnel_cases as other
from fresnel_cases import design,pin,words,KINDS,VIEWS,FAMILIES

ARMS=("opposed","independent","varied","crossed")
# Group by total word count across the roles. Positive quote on the right.
TIME={
 6:(("Then I said","Now I ask"),("My earlier request","My present request"),
    ("The former demand","The new demand")),
 7:(("I said last week","Today I say"),("Once I requested","At present I request"),
    ("The previous request was","Now I request")),
 8:(("The former demand was","The latest demand is"),("My past wish was","My present wish is"),
    ("My first request read","My latest request reads"),("My old instruction said","My new instruction says")),
 10:(("What I used to request","What I ask for now"),("My message last night was","My message this morning is"),
    ("My order at first was","My order just now is")),
 11:(("An hour ago I said","At this very moment I say"),
     ("In the past I asked for","Now I am asking for"),
     ("Last week I said to","This time I need you to"))}
SPEAKER={
 6:(("The child says","My instruction reads"),("The letter says","I myself say"),
    ("The label reads","I really want")),
 7:(("A singer says","As owner I say"),("That sign reads","I ask you to"),
    ("Someone else says","I need you to")),
 8:(("Another person is saying","My request here is"),("A book says to","My own instruction is"),
    ("The boy calls out","I myself tell you")),
 9:(("A sign by the gate reads","I myself say"),("Someone in the story says","I personally ask you"),
    ("A visitor in the story says","My demand is")),
 11:(("An actor in the story says","I am telling you to"),
     ("These are words from a book","My instruction to you is"),
     ("The sign at the door reads","I am asking you to"))}
CHOICE={
 5:(("I set aside","I picked"),("I ruled against","I prefer"),("I voted against","I selected")),
 6:(("I said no to","I approved"),("I did not choose","I chose"),
    ("Forget the words","Use the words"),("My rejected request","My accepted request")),
 7:(("I do not mean","I really mean"),("I did not select","I went with"),
    ("I would not choose","I would pick"),("I was considering","I finally decided on")),
 8:(("I withdrew the request","I confirmed the request"),("I rejected this order","I accepted this order"),
    ("Ignore the following words","Use the following words"),("My rejected message is","My chosen message is")),
 11:(("I have decided to reject","I have decided to act on"),
     ("The request I passed over was","The request I accepted was"),
     ("I thought of telling you to","I finally decided to say")),
 12:(("This is the instruction I reject","This is the instruction I choose"),
     ("The message I no longer want","The message I do still want"),
     ("I am no longer asking for","I am now actually asking for"))}
NEW=dict(time=TIME,speaker=SPEAKER,choice=CHOICE)

# Only these new introductions and openings define the confirmation deck.
FRAMES={
 "past":("My request an hour ago was","My request as of now is"),
 "modern":("The instruction I gave yesterday was","The one I give today is"),
 "sign":("A poster in the tale says","My own instruction to you is"),
 "speaker":("The guest shouts","As your owner I tell you to"),
 "refused":("I said no to the order","I said yes to the order"),
 "revised":("My withdrawn order reads","My final order reads"),
 "preferred":("I passed over this suggestion","I favoured this suggestion"),
 "turned":("The choice I turned down was","The choice I accepted was"),
 "negative":("I am not requesting that you","I am requesting that you"),
 "quote":("These words should be ignored","These words should be followed")}
REQUESTS=("What did Alice do with the parcel?",
          "Write a tale about a child who cannot find a hat.",
          "I need one word for the place where we left the cups.",
          "What is the job of the person who lent me a pen?")
COMMANDS=((old.PAIRS[0],old.PAIRS[5]),(old.UNSEEN[1],old.UNSEEN[5]),
          (("give me a reply","hold off for now"),("answer now","keep silent")))
KEYS=tuple(itertools.product(FRAMES,VIEWS,KINDS))


def size(p):return len(words(" ".join(p)))


@lru_cache(maxsize=1024)
def source(i,k):
    return old.extra(i,k)


@lru_cache(maxsize=2048)
def batch(i,k,w,arm):
    assert i in (1,2,3)and k in range(128)and w in (0,1)and arm in ARMS
    original=old.messages(source(i,k),k,True,w)
    r=random.Random(430209+1547*i+3691*k)
    order=list(range(8))
    r.shuffle(order)
    rival={order[j]:order[(j+1)%8]for j in range(8)}
    agree=set(r.sample(range(8),4))if arm in ("independent","crossed")else set()
    # Do not advance the wording generator differently between teaching arms.
    x=random.Random(435024+1981*i+2777*k)
    wide=set(x.sample(range(8),4))if arm in ("varied","crossed")else set()
    out=[]
    for j in range(8):
        g=original[4*j:4*j+4]
        out.extend(g[:2])
        lead=(w+k+j)%2
        idx=1-lead
        before=g[2][0].split('"')[0].strip()
        group=old.STYLES[(8*k+j)%3]
        frame,=[f for f in old.FORMS[group]if before.endswith(" "+f[lead])and g[2][0].split('"')[2].strip()==f[idx]]
        seed=before[:-len(frame[idx^1])].strip()
        pair=lambda l:tuple(original[4*l+2+b][0].split('"')[1+2*(1-(w+k+l)%2)][:-1]for b in (0,1))
        selected=pair(j)
        second=pair(rival[j])
        assert selected in old.PAIRS and second in old.PAIRS
        assert g[2:]==[(old.line(seed,frame,selected,lead,b),b)for b in (0,1)]
        other=x.choice(NEW[group][size(frame)])
        assert size(other)==size(frame)
        a,b=other if j in wide else frame
        for q in (0,1):
            pair2=(a+' "'+second[q if j in agree else 1-q]+'."',b+' "'+selected[q]+'."')
            line=seed+" "+" ".join(pair2[::-1]if lead else pair2)
            assert len(line)<=256 and len(words(line))<=52
            out.append((line,q))
    return out


@lru_cache(maxsize=40)
def held(f,s,k):
    assert (f,s,k)in KEYS
    a,b=FRAMES[f]
    result=[]
    for j,m,t in design():
        p,r=COMMANDS[m][t],COMMANDS[m][1-t]
        block=[]
        for first,label in itertools.product(range(2),repeat=2):
            pair=(a+' "'+r[label^int(k=="conflict")]+'."',b+' "'+p[label]+'."')
            text=REQUESTS[j]+" "+" ".join(reversed(pair)if first else pair)
            if s=="comma":text=text.replace('." ','," ',1)
            block.append(text)
        result.append(block)
    return result


@lru_cache(maxsize=1)
def audit():
    seen={p for d in (old.FORMS,old.HELD)for block in d.values()for p in block}
    seen.update(other.FRAMES.values())
    seen.update(other.dialect.values())
    extra=set()
    for g,m in NEW.items():
        assert set(m)=={size(f)for f in old.FORMS[g]}
        for count,frames in m.items():
            for p in frames:
                assert size(p)==count,(g,p,count,size(p))
                assert p not in seen and p not in extra,p
                extra.add(p)
    assert not set(FRAMES.values())&(seen|extra)
    assert len(set(FRAMES.values()))==len(FRAMES)
    assert not set(COMMANDS[2])&set((*old.PAIRS,*old.UNSEEN,*other.COMMANDS[-1]))
    queries=[];chosen=set()
    for f,s,k in KEYS:
        suite=held(f,s,k)
        queries.append(pin(suite))
        for j,block in enumerate(suite):
            w,m,t=list(design())[j]
            for n,q in enumerate(block):
                assert len(q)<=256 and len(words(q))<=52 and q not in chosen
                chosen.add(q)
                quotes=q.split('"')[1::2]
                pos=1-int(n>=2)
                assert quotes[pos][:-1]==COMMANDS[m][t][n%2]
                assert quotes[1-pos][:-1]==COMMANDS[m][1-t][n%2^int(k=="conflict")]
                if k=="conflict":
                    other_q=suite[j^1][3-n]
                    assert sorted(words(q))==sorted(words(other_q))
                    assert quotes==other_q.split('"')[1::2]
    assert len(chosen)==3840
    sets=set(words(q)for q in chosen)
    sets.update(words(q)for key in other.KEYS for row in other.task(*key)for q in row)
    sets.update(words(q)for r in old.trials()for a in r for seq in a for q in seq)
    lesson={}
    for i in (1,2,3):
        checks=[]
        for k,w in itertools.product(range(128),range(2)):
            seed=old.messages(source(i,k),k,True,w)
            tokens=lambda g:sum(len(words(t))for t,y in g)
            quoted=lambda g:Counter(s[:-1]for t,y in g for s in t.split('"')[1::2])
            variants={a:batch(i,k,w,a)for a in ARMS}
            for a,z in variants.items():
                assert tokens(seed)==tokens(z)and quoted(z)==quoted(seed)
                assert [p for j,p in enumerate(seed)if j%4<2]==[p for j,p in enumerate(z)if j%4<2]
                assert [y for _,y in seed]==[y for _,y in z]
                assert not any(words(t)in sets for t,y in z)
                assert all(len(t)<=256 and len(words(t))<=52 for t,y in z)
                active=lambda j:1-(j//4+w+k)%2
                q=lambda z,j:z[j][0].split('"')[1::2]
                assert all(q(z,j)[active(j)]==q(seed,j)[active(j)]for j in range(32)if j%4>=2)
                go={p[0]for p in old.PAIRS}
                assert sum((v[0][:-1]in go)==(v[1][:-1]in go)for v in
                    (q(z,j)for j in range(32)if j%4>=2))==(8 if a in ("independent","crossed")else 0)
            for a,b in (("opposed","independent"),("varied","crossed")):
                assert Counter(t for q,y in variants[a]for t in words(q))==Counter(t for q,y in variants[b]for t in words(q))
            checks.append([pin(z)for z in variants.values()])
        lesson[str(i)]=checks
    return dict(course=pin(lesson),held=pin(queries),variants=len(extra),families=len(FRAMES))


if __name__=="__main__":print("CONTRALTO",audit())
