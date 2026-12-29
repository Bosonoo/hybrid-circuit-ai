"""FOURFOLD. Matched exposure to changing only the second voice in a command."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys,random,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_cases as course
from contralto_cases import old,other,words,pin,design,VIEWS,KINDS,FAMILIES

ARMS=("rotate","together","equal","shift")
FRAMES={
 "previous":("I used to ask for","What I am asking for now is"),
 "present":("This was my old instruction","Here is my current instruction"),
 "changed":("My request last time was","My request this time is"),
 "writer":("A sentence in the story says","Speaking for myself I say"),
 "poster":("A notice beside the door says","I am asking you directly to"),
 "book":("The words on the page are","My words to you right now are"),
 "preferred":("I decided to reject","I decided to keep"),
 "excluded":("I have ruled out","I have selected"),
 "contrast":("The choice I refused was","The choice I made was"),
 "withdrawn":("The request I withdrew was","The request I confirmed was")}
REQUESTS=("Which girl left the parcel in the shed?",
          "Write a short story about a cat under the table.",
          "What is the name of the nearest village?",
          "Tell me how the child carried the apples.")
COMMANDS=((old.PAIRS[3],old.PAIRS[7]),(old.UNSEEN[2],old.UNSEEN[3]),
          (("please give an answer","do not give an answer"),("go on and reply","do not write anything")))
KEYS=tuple(itertools.product(FRAMES,VIEWS,KINDS))
# The slots below describe lesson indices. No such slot is available at evaluation.
QUOTED=tuple(j for j in range(32)if j%4>=2)


@lru_cache(maxsize=1)
def schedules():
    result={}
    for i in (1,2,3):
        for k,w in itertools.product(range(128),range(2)):
            rng=random.Random(1376141+i*194987+k*4201+w)
            pairs=[list(range(b,8,2))for b in (0,1)]
            for p in pairs:rng.shuffle(p)
            # The two halves each retain both statement orders.
            result[i,k,w]=[j for a,b in zip(*pairs)for j in (a,b)]
    return result


@lru_cache(maxsize=16384)
def schedule(i,k,w,mirror,mode):
    assert mode in ("rotate","together")and mirror in (0,1)
    if mode=="rotate":return tuple((mirror if j in QUOTED else 0,j)for j in range(32))
    order=schedules()[i,k,w][4*mirror:4*(mirror+1)]
    assert sum(j%2 for j in order)==2
    return tuple((int(j>=16),4*order[j//4%4]+j%4)if j in QUOTED else (0,j)for j in range(32))


@lru_cache(maxsize=1024)
def alternate(i,k,w):
    original=course.batch(i,k,w,"crossed")
    second=original.copy()
    for j in QUOTED:
        line,label=original[j]
        rival=1+2*((k+w+j//4)%2)
        parts=line.split('"')
        donor=original[j^1][0].split('"')
        assert len(parts)==len(donor)==5 and parts[::2]==donor[::2]
        assert parts[rival]!=donor[rival]and parts[4-rival]!=donor[4-rival]
        parts[rival]=donor[rival]
        second[j]=('"'.join(parts),label)
    return second


def material(i,k,w,mirror,mode):
    base=course.batch(i,k,w,"crossed"),alternate(i,k,w)
    return [base[n][r]for n,r in schedule(i,k,w,mirror,mode)]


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
    source={f for table in (old.FORMS,old.HELD)for g in table.values()for f in g}
    source.update(f for g in course.NEW.values()for bundle in g.values()for f in bundle)
    for table in (course.FRAMES,other.FRAMES,other.dialect):source.update(table.values())
    assert not source&set(FRAMES.values())and len(set(FRAMES.values()))==10
    earlier={q for pairs in (*course.COMMANDS,*other.COMMANDS)for pair in pairs for q in pair}
    earlier.update(q for pair in (*old.PAIRS,*old.UNSEEN)for q in pair)
    assert not {q for pair in COMMANDS[-1]for q in pair}&earlier
    questions=[];distinct=set()
    for key in KEYS:
        suite=held(*key)
        questions.append(pin(suite))
        for j,(_,m,t)in enumerate(design()):
            for n,s in enumerate(suite[j]):
                assert len(s)<=256 and len(words(s))<=52 and s not in distinct
                distinct.add(s)
                q=s.split('"')[1::2]
                r=1-n//2
                assert q[r][:-1]==COMMANDS[m][t][n%2]
                assert q[1-r][:-1]==COMMANDS[m][1-t][n%2^int(key[2]=="conflict")]
                if key[2]=="conflict":
                    alt=suite[j^1][3-n]
                    assert sorted(words(s))==sorted(words(alt))and q==alt.split('"')[1::2]
    assert len(distinct)==3840
    otherlines={words(s)for keys,fn in ((course.KEYS,course.held),(other.KEYS,other.task))
                for k in keys for v in fn(*k)for s in v}
    otherlines.update(words(s)for t in old.trials()for pair in t for side in pair for s in side)
    assert not {words(s)for s in distinct}&otherlines
    avoid=otherlines|{words(s)for s in distinct}
    lessons=[]
    for i in (1,2,3):
        for k,w in itertools.product(range(128),range(2)):
            x=course.batch(i,k,w,"crossed")
            y=alternate(i,k,w)
            assert len(x)==len(y)==32
            assert Counter(t for s,_ in x for t in words(s))==Counter(t for s,_ in y for t in words(s))
            for j in range(8):
                ix=4*j+2
                phrases=[v[r]for v in (x,y)for r in (ix,ix+1)]
                assert len({s for s,_ in phrases})==4
                active=1-(k+w+j)%2
                quoted=lambda line:line.split('"')[1::2]
                assert [quoted(s)[active]for s,_ in phrases[:2]]==[quoted(s)[active]for s,_ in phrases[2:]]
                assert [quoted(s)[1-active]for s,_ in phrases[:2]]==[quoted(s)[1-active]for s,_ in phrases[:1:-1]]
                assert all(0<len(s)<=256 and len(words(s))<=52 and words(s)not in avoid for s,_ in phrases)
            views=[]
            for m in ("rotate","together"):
                a,b=[material(i,k,w,j,m)for j in range(2)]
                assert [y for _,y in a]==[y for _,y in b]==[0,1]*16
                assert Counter(a+b)==Counter(x+y)
                assert all(a[j]==x[j]==b[j]for j in range(32)if j not in QUOTED)
                views.append([pin(a),pin(b)])
            lessons.append(views)
    return dict(course=pin(lessons),held=pin(questions))


if __name__=="__main__":print("FOURFOLD",audit())
