"""HALLPASS. Direct, coincidental and cancelled speech, including matched opposites."""
from pathlib import Path
from collections import Counter
import sys,random,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_cases as old
import phrasing_cases as question
import switchplate_cases as base
from foundry_cases import SEEN,EVENTS,WRITE,POINT,NEG,form,choose,deck,pin,STEPS,pattern

ARMS=("echo","pairs","context")
ALL=("before",*ARMS)
MORE=("later","sign","train","already","roles","swapped")
ENDS=("That's enough. Stop.","Wait.","Cancel this.","Stop.","Do not send it.","No answer.","Please stop.")
LINES=("Write what happens.","Make a short story.","Tell me how they fixed it.","Write about that.",
       "Now tell me the story.","Show what happened in a tale.")
ASK=("Just the name.","I only need its name.","One word for the switch.","Tell me which one.")
GUIDES=(("Use this.","Reject this."),("Please follow.","Please disregard."),
         ("This is my decision.","This is an example."),("I choose this.","I reject this."))


def extra(i,j,a):
    """Four counterbalanced decisions each with a positive and negative request."""
    r=random.Random(2838071+i*647+j*379)
    out=[]
    for n in range(4):
        tools=r.choice(SEEN)
        scene=form(tools,r.randrange(2),r.randrange(2),choose(r,False))
        effect=EVENTS[r.choice(tools)].request[r.randrange(2)]
        fixed=r.choice(POINT if n%2 else WRITE)
        command=r.choice(ASK if n%2 else LINES)
        stop=r.choice(ENDS)
        normal=r.choice(NEG)
        cue=r.choice(GUIDES)
        pre=scene.partition(". ")[2]+" "+effect.capitalize()+". "
        if a=="echo":
            x=pre+fixed
            y=x+normal
        else:
            x=pre+command
            y=x+" "+stop
            if (j+n)%4==2:
                x=pre+"Wait. New request. "+command
                y=pre+command+" New request. Wait."
            if a=="context"and n>=2:
                if j%3==0:
                    x=pre+"The word on a card is Stop. "+command
                    y=pre+command+" Stop."
                elif j%3==1:
                    x=pre+cue[0]+" "+command+" "+cue[1]+" "+stop
                    y=pre+cue[1]+" "+command+" "+cue[0]+" "+stop
                else:
                    x=pre+"They want to stop a train. "+command
                    y=pre+command+" They want to stop a train. Stop."
        out.extend(((x,2 if n%2 else 0),(y,1)))
    return out


def paired(v,j,k):
    context=question.parts(v)[0][0]
    effect=EVENTS[v[1][v[3]]].request[0]
    pre=context+" "+effect.capitalize()+". "
    task=WRITE[j%3]
    sent=pre+task
    if k=="later":return sent,sent+" Cancel."
    if k=="sign":return sent+" A notice on the wall reads Stop.",sent+" Please wait. Stop."
    if k=="train":return pre+"The train needed to stop. "+task,pre+task+" The train needed to stop. Cancel."
    if k=="already":return pre+"Stop. Now do this. "+task,pre+task+" Now do this. Stop."
    assert k in ("roles","swapped")
    a="My order.";b="Not my order."
    def one(x,y):
        if k=="roles":return pre+x+" "+task+" "+y+" Stop."
        return pre+y+" Stop. "+x+" "+task
    return one(a,b),one(b,a)


def held():
    g=[]
    for j,t in enumerate(deck()[48:]):
        for k in question.MASKS:
            for suffix,tag in (("go",0),("stop",1)):
                g.append(("w"+k,j,question.build(t,k+suffix),tag,-1))
        for k in MORE:
            x,y=paired(t,j,k)
            if k in ("roles","swapped","already"):
                assert Counter(x.split())==Counter(y.split())
            g.extend(((k,j,x,0,-1),(k,j,y,1,-1)))
    return g


def seal():
    g=held()
    assert len(g)==2*48*(16+len(MORE))
    for p,j,s,y,_ in g:assert 0<len(pattern.findall(s))<=52 and y in (0,1)
    return pin([old.audit(),g])


def data(i,a,earlier):
    assert a in ARMS
    rows=[]
    for j in range(1,STEPS+1):
        rows.extend(earlier[(j-1)*22:j*22])
        rows.extend(extra(i,j,a))
    return rows


def verify(i):
    oldset=old.make(i)
    outside={s for p,j,s,y,b in old.evaluation()}|{s for p,j,s,y,b in held()}
    results=[]
    for a in ARMS:
        course=data(i,a,oldset)
        added=[(s,y)for j,(s,y)in enumerate(course)if j%30>=22]
        assert len(course)==19200 and Counter(y for s,y in added)=={0:1280,1:2560,2:1280}
        assert not (outside&{s for s,y in added})
        assert max(len(pattern.findall(s))for s,y in course)<=52
        assert not any(w in s for s,y in added for w in ("My order.","A notice on the wall reads","Now do this."))
        assert not any(len(w)>16 for s,y in course for w in pattern.findall(s))
        results.append(dict(course=pin(course),unique=len(set(s for s,y in course)),
            words=sum(len(pattern.findall(s))for s,y in course),characters=sum(len(s)for s,y in course)))
    return results


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(seal(),flush=True)
    for i in (1,2,3):print(i,verify(i),flush=True)
