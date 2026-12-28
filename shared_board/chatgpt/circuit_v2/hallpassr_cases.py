"""HALLPASSR. Equal words with the active and rejected directives reversed."""
from pathlib import Path
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hallpass_cases as c
from hallpass_cases import SEEN,EVENTS,WRITE,POINT,form,choose,deck,pin,STEPS,pattern,old,question

ARMS=("role","point","foil","anchor")
ALL=("before",*ARMS)
NEW=("voice","voice_back","skip","skip_back","signage","example","replace","replace_back")
MORE=(*c.MORE,*NEW)
ORDERS=(("My instruction.","Not my instruction."),("This is my choice.","This is not my choice."),
       ("Do this.","Do not do this."),("My plan.","Not my plan."),("My call.","Not my call."),
       ("This counts.","This does not count."),("This is for you.","This is not for you."),
       ("Follow this.","Do not follow this."),("My message.","Not my message."),
       ("My wish.","Not my wish."),("My decision.","Not my decision."))
TASKS=(*c.LINES,"Write a tale.","Write about what happened.","Tell us what happened.",
       "Write about the person.","Describe how it happened.","Tell us a story.")
WORDS=(*c.ASK,"Give the name.","Which switch should I press?","What was the switch called?")
STOP=(*c.ENDS,"Cancel.","That is all.","Stay quiet.","Do not start.","No reply.","Keep quiet.")
CARDS=("The label says","I saw the word","The card reads","The poster says","On the sign it says")


def pair(pre,left,right,first):
    l=pre+left[0]+" "
    x=l+left[1]
    mid=x+" "+right[0]+" "
    line=mid+right[1]
    pos=[(len(pattern.findall(l)),len(pattern.findall(x))),
         (len(pattern.findall(mid)),len(pattern.findall(line)))]
    return line,pos[int(not first)],pos[int(first)]


def extra(i,j):
    rng=random.Random(1323011+j*4129+239*i)
    batch=[]
    for n in range(4):
        tools=rng.choice(SEEN)
        start=form(tools,rng.randrange(2),rng.randrange(2),choose(rng,False))
        need=EVENTS[rng.choice(tools)].request[rng.randrange(2)]
        pre=start.partition(". ")[2]+" "+need.capitalize()+". "
        active=2 if n%2 else 0
        task=rng.choice(WORDS if active else TASKS)
        stop=rng.choice(STOP)
        if n<2:
            good,bad=rng.choice(ORDERS)
            texts=(task,stop)if j%2==n else(stop,task)
            for sent,label in ((task,active),(stop,1)):
                first=texts[0]==sent
                x,chosen,other=pair(pre,(good if first else bad,texts[0]),(bad if first else good,texts[1]),first)
                batch.append((x,label,chosen,other))
            assert Counter(batch[-2][0].split())==Counter(batch[-1][0].split())
        else:
            if (n+j)%4==0:
                x=pre+task+" "+rng.choice(CARDS)+" Stop."
                y=pre+task+" Please stop."
            elif (n+j)%4==1:
                x=pre+stop+" Another request. "+task
                y=pre+task+" Another request. "+stop
            else:
                x=pre+task
                y=x+" "+stop
            for line,label in ((x,active),(y,1)):
                batch.append((line,label,(-1,-1),(-1,-1)))
    return batch


def paired(t,j,k):
    head=question.parts(t)[0][0]
    goal=EVENTS[t[1][t[3]]].request[1]
    pre=head+" "+goal.capitalize()+". "
    task=WRITE[(j+1)%3]
    if k=="signage":
        return (pre+task+" A shop window says Stop.",pre+task+" I am asking you to stop.")
    if k=="example":
        return (pre+"The title of the story is Stop. "+task,pre+task+" Please stop now.")
    kind=k.split("_")[0]
    good,bad=dict(voice=("My command.","Not my command."),skip=("Do this now.","Do not do this now."),
                  replace=("My actual request.","My earlier suggestion."))[kind]
    def make(a,b):
        one=a+" "+task
        two=b+" Stop."
        return pre+(" ".join((two,one)if k.endswith("_back")else(one,two)))
    return make(good,bad),make(bad,good)


def held():
    out=c.held()
    for j,t in enumerate(deck()[48:]):
        for k in NEW:
            a,b=paired(t,j,k)
            if k not in ("example","signage"):
                assert Counter(a.split())==Counter(b.split())
            out.extend(((k,j,a,0,-1),(k,j,b,1,-1)))
    return out


def seal():
    data=held()
    assert len(data)==2880
    assert max(len(pattern.findall(s))for _,_,s,_,_ in data)<=52
    earlier={s for p,j,s,y,t in c.held()}
    assert all(s not in earlier for p,j,s,y,t in data if p in NEW)
    return pin([old.audit(),data])


def data(i,earlier):
    out=[]
    for j in range(1,STEPS+1):
        out.extend((*v,(-1,-1),(-1,-1))for v in earlier[(j-1)*22:j*22])
        out.extend(extra(i,j))
    return out


def verify(i):
    original=old.make(i)
    skip={s for p,j,s,y,t in (*old.evaluation(),*held())}
    raw=data(i,original)
    z=[(x,y)for x,y,g,h in raw]
    added=[(s,y)for j,(s,y)in enumerate(z)if j%30>=22]
    assert len(z)==19200 and Counter(y for s,y in added)=={0:1280,1:2560,2:1280}
    assert not skip&{s for s,y in added}
    assert max(len(pattern.findall(s))for s,y in z)<=52
    assert sum(v[2][0]>=0 for v in raw)==2560
    assert all(not any(k in s for k in ("My command.","My order.","My actual request.","A shop window says"))for s,y in added)
    return dict(course=pin(z),lessons=pin(raw),unique=len({s for s,y in z}),
                words=sum(len(pattern.findall(s))for s,y in z),characters=sum(len(s)for s,y in z))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(seal(),flush=True)
    for i in (1,2,3):print(i,verify(i),flush=True)
