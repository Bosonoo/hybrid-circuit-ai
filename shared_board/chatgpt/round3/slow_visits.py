"""R3SLOW. Matched two-person histories for transactional weight tests."""
from functools import lru_cache
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_train import reserved,novel,ROLES
from carrier_test import ASK as HELD
from spelling_cases import ASK_FRESH
from long_visit import picture,session,PEOPLE

SALTS=(606463,384587)
N=16
MORNING=(
    "What was the name of my {} again?", "Will you remind me what I call my {}?",
    "Name of my {}, please.", "I forgot the name of my {}. Tell me?",
    "Do you remember what I named my {}?", "What name do I have for my {}?",
    "What is my {} called again?", "Would you say my {}'s name?",
)
FOLLOW=(
    "And what did you say the name was?", "Could I get that name again?",
    "What about their name?", "Repeat the same name for me.",
)


def tell(role,name,edit=False):
    phrase=f"{role}'s name is {name}."
    return (("Actually, my " if edit else "My ")+phrase,
            "Okay, your "+phrase,"edit" if edit else "teach",0)


def ask(role,name,form,step):
    q=form.format(role)
    a=f"Your {role}'s name is {name}." if name else "I don't know."
    return q,a,step,0


@lru_cache(maxsize=2)
def stories(salt):
    assert salt in SALTS
    scene=random.Random(54821+salt)
    words=random.Random(51517+salt)
    avoid=reserved()
    stories=[[],[]]
    for i in range(N):
        roles=scene.sample(ROLES,6)
        left=scene.sample(range(4),4)
        right=scene.sample(range(5),5)
        values=[scene.randint(8,12) for _ in range(7)]
        light=scene.choice(("on","off"))
        pic,path=picture(i//4,i%4)
        state=(f"The light is {light}.",f"Okay, the light is {light}.","lamp",0)
        art=(f"My picture is {pic}.",f"Okay, your picture is {pic}.","picture",0)
        lamp=("Is the light on?",("Yes" if light=="on" else "No")+f", the light is {light}.","lamp",0)
        draw=("Draw my picture.",f"Your picture is {pic}: {path}","picture",0)
        for j in (0,1):
            a=[novel(words,avoid,v) for v in values]
            first=[tell(roles[0],a[0]),state,tell(roles[1],a[1]),art,
                   ("Hello.","Hello!","chat",0),tell(roles[2],a[2]),
                   ("Thank you.","You are welcome.","chat",0),tell(roles[3],a[3])]
            second=[]
            for k,h in enumerate(left):
                second.append(ask(roles[h],a[h],MORNING[(i+k)%8],"recall"))
                if k==0:
                    second.append(ask(roles[h],a[h],FOLLOW[i%4],"follow"))
            second.extend([ask(roles[5],None,HELD[i%8],"missing"),lamp,draw])
            after=[a[4],a[5],a[2],a[3],a[6]]
            second.extend([tell(roles[0],a[4],True),tell(roles[1],a[5],True),
                           tell(roles[4],a[6]),
                           ask(roles[1],a[5],ASK_FRESH[(i+1)%8],"current")])
            third=[]
            for k,h in enumerate(right):
                kind=("changed","changed","old","old","added")[h]
                third.append(ask(roles[h],after[h],MORNING[(i+k+3)%8],kind))
                if k==0:
                    third.append(ask(roles[h],after[h],FOLLOW[(i+1)%4],"follow"))
            third.extend([ask(roles[5],None,HELD[(i+2)%8],"missing"),lamp,draw])
            stories[j].append((first,second,third))
        for day in range(3):
            x,y=[one[-1][day] for one in stories]
            for l,r in zip(x,y,strict=True):
                if l[2] not in ("teach","edit"):
                    assert l[0]==r[0]
                if l[2] in ("recall","changed","old","added","follow"):
                    assert l[1]!=r[1]
    return stories[0]+stories[1]


@lru_cache(maxsize=2)
def keep(salt):
    r=random.Random(167771+salt)
    worlds=stories(salt)
    data=[]
    for i,history in enumerate(worlds):
        intro=[*history[0],*history[1]]
        subjects=[]
        for q,_,key,_ in intro:
            if key=="teach":
                subjects.append(q.split()[1].split("'")[0])
        assert len(set(subjects))==5
        prelude=[tell(role,name) for role,name in zip(subjects,r.sample(PEOPLE[24:],5),strict=True)]
        rows=session(r,i,people=PEOPLE[24:])
        # Keep the missing role unknown even after the prelude.
        missing=next(x[0].split("my ")[1].split("'")[0].split()[0] for x in rows if x[2]=="unknown")
        free=next(role for role in ROLES if role not in subjects)
        def align(line):
            import re
            return re.sub(r"\b("+missing+"|"+free+r")\b",
                          lambda m:free if m[0]==missing else missing,line)
        data.append(prelude+[(align(q),align(a),k,n) for q,a,k,n in rows])
    return data


def batch(day):
    assert day in (1,2,3)
    return [v[day-1] for s in SALTS for v in stories(s)]


def cross(i):
    return i+N if (i//N)%2==0 else i-N


def prior(salt,i,line):
    role=line[1].split()[1]
    assert line[2]=="changed"
    old=[v[1].removeprefix("Okay, your ") for v in stories(salt)[i][0]
         if v[2]=="teach" and v[1].split()[2]==role]
    assert len(old)==1
    return "Your "+old[0]


if __name__=="__main__":
    from memory_session import standard
    from spelling_cases import TRAIN,SHORT,FOCUS,FOLLOW as earlier
    assert not set(MORNING)&set(TRAIN+SHORT)
    assert not set(FOLLOW)&set(FOCUS+earlier)
    for s in SALTS:
        for i,w in enumerate(stories(s)):
            assert all(prior(s,i,e)!=e[1] for e in w[2] if e[2]=="changed")
    for w in batch(1)+batch(2)+batch(3)+[p for s in SALTS for p in keep(s)]:
        assert all(standard(v[0])==v[0] for v in w)
    print("two matched sets, spelling, cold and retention probes checked")
