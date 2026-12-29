"""BARTER. Questions from one experience. Synthetic teachers stay outside the writer."""
from pathlib import Path
import random, sys, hashlib, re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as w
from worksheet_cases import pin, put

ARMS=("fork","swap","random","aux","serial")
STEPS=640
RANK=4
SIZE=4
KEYS=("giver","receiver","start","amount","left","right")
FIRST=("How many were there for each person at first?","How many did each person start with?",
       "What did they each begin with?","What was the number for each before this?")
MOVED=("How many moved in that exchange?","How many changed hands?",
       "How many went from one person to the other?","What number did the other person receive?")
CLOCK=("account","giver","receiver","start","amount","left","right","test","keep")


def compatible(a,b):
    n,k=a
    p,q=b
    return len({n,k,p,q})==4 and len({n+k,n-k,p+q,p-q})==4


def scene(r,items,people,x):
    n,k=items
    left,right=people
    intro=r.randrange(4)
    style=r.randrange(4)
    voice=r.randrange(2)
    first=r.randrange(2)
    suffix=r.choice(w.COUNTING)
    names=r.choice(w.WHO)
    word=r.randrange(8)==0
    stay=r.choice(w.STOP)
    form=r.choice(w.ASK)
    prompts=(*(s.format(x=x)+" "+names for s in r.choice(w.ROLES)),
             r.choice(FIRST)+" "+suffix,r.choice(MOVED)+" "+suffix,
             *(form.format(name=u,x=x)+" "+suffix for u in people))
    focus=r.randrange(2)
    keep=r.randrange(2)
    rows=[]
    for reverse in (0,1):
        a,b=people[reverse],people[1-reverse]
        head,move=w.scene(a,b,n,k,x,intro,style,voice,reverse^first,word)
        at=put(head+" "+move+" "+stay,"",w.OLD)
        replies=(a,b,str(n),str(k),str(w.calc(n,k,not reverse)),str(w.calc(n,k,reverse)))
        parts=tuple(put(q,y,d)for q,y,d in zip(prompts,replies,(w.EN,w.EN,w.NUM,w.NUM,w.USE,w.USE),strict=True))
        rows.append(dict(history=(at,*parts,parts[4+focus],parts[2+keep]),pairs=items,focus=focus,
                         direction=reverse^focus,voice=voice,first=first,word=int(word)))
    assert rows[0]["history"][0][0]!=rows[1]["history"][0][0]
    assert bag(rows[0]["history"][0][0])==bag(rows[1]["history"][0][0])
    assert [t[0]for t in rows[0]["history"][1:]]==[t[0]for t in rows[1]["history"][1:]]
    return rows


def bag(message):return Counter(re.findall(r"[A-Za-z]+|[0-9]+|[^\w\s]",message))


def matched(i,j):
    # In every 16-update group a direction from another world is equally likely
    # to be the same or the opposite. No correlation with position or voice is needed.
    k,idx=divmod(j-1,16)
    return idx in random.Random(62507*i+60319*k+4133).sample(range(16),8)


def lesson(i,j):
    assert i in (1,2,3) and 1<=j<=STEPS
    r=random.Random(31649+i*37447+j*42787)
    a=r.choice(w.PRACTICE)
    b=r.choice([p for p in w.PRACTICE if compatible(a,p)])
    people=r.sample(w.PEOPLE,4)
    x,y=r.sample(w.THINGS,2)
    sets=scene(r,a,people[:2],x)+scene(r,b,people[2:],y)
    routes=list(range(SIZE))
    r.shuffle(routes)
    mirror=not matched(i,j)
    for k,e in enumerate(sets):
        peer=[q for q,f in enumerate(sets)if q//2!=k//2 and f["direction"]==e["direction"]^mirror]
        assert len(peer)==1
        e.update(donor=routes.index(peer[0]),twin=routes.index(k^1))
    return [sets[u]for u in routes]


def targets(events,mode):
    # Only the duplicate count is assigned a counterfactual answer. The duplicate
    # operand exposes unintended changes. Every answer already occurs literally
    # in ordinary practice with the corresponding text in the recipient pair.
    assert mode in ARMS and len(events)==SIZE
    result=[]
    for u,e in enumerate(events):
        lines=e["history"]
        donor=events[e["donor"]]
        assert donor["donor"]==u and compatible(e["pairs"],donor["pairs"])
        if mode in ("swap","random"):
            amount=w.calc(*e["pairs"],not donor["direction"])
            assert str(amount)!=donor["history"][7][1]
            test=lines[7]
            test=(test[0],str(amount),*test[2:])
            assert test in (lines[7],events[e["twin"]]["history"][7])
            lines=(*lines[:7],test,lines[8])
        result.append(lines)
    assert Counter(t for group in result for t in group)==Counter(t for e in events for t in e["history"])
    return result


def audit(i):
    stream=hashlib.sha256()
    counts=Counter()
    unique=set()
    for j in range(1,STEPS+1):
        rows=lesson(i,j)
        factual=targets(rows,"fork")
        changed=targets(rows,"swap")
        assert (factual==changed)==matched(i,j)
        stream.update(pin(rows).encode())
        for e in rows:
            unique.add(e["pairs"])
            counts[e["direction"],e["voice"],e["first"],e["word"]]+=1
    assert unique==set(w.PRACTICE) and len(counts)==16
    assert sum(matched(i,j)for j in range(1,STEPS+1))==STEPS//2
    return stream.hexdigest()


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
