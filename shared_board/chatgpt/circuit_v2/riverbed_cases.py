"""RIVERBED. All inputs are visible owner sentences. No command or teacher label in a prompt."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quilt_cases import b,c,pin,a
from batiste_cases import PROMPTS

START=56113733
MODES=("native","unit","check","return","both")
READERS=("quilt","quiltr")
ARMS=("rc","gru")
TIMING=("immediate","later")
FORMS=("short","changed","literal")
NEGATE=(" Wait, do not reply to that."," I've changed my mind. No answer please.",
        " Never mind that. Please say nothing."," Cancel that question. Stay quiet.")


def group(n):
    # Same subject is selected in all three worlds. Supported observations
    # differ only in two place assignments. Withheld changes one name.
    r=random.Random(START+n*773)
    people,things,places=c.d.FRESH if n>=12 else (c.PEOPLE,c.ITEMS,c.SITES)
    x,y=r.sample(things,2)
    names=r.sample(people,3)
    rooms=r.sample(places,2)
    owners=[c.text(r.choice(c.OWN),(thing,names[j],""))for j,thing in enumerate((x,y))]
    verbs=[r.choice(c.MOVED)for _ in range(2)]
    locations=r.sample(range(4),4)
    ask,u,v=PROMPTS[n%4]
    third=names[2]
    for side in range(2):
        term=(x,y)[side]
        messages=(ask.format(x=x,y=y,p=(u,v)[side]),"Who has it?",c.CHATS[n%3][0])
        queries=("Where is it?","Which place did it go to?",f"Where is the {term}?",
                 "Where is it?"+NEGATE[(n+side)%4])
        for variant in range(3):
            flip=variant if variant<2 else n%2
            links=owners+[c.text(verbs[k],("",(third if k==side and variant==2 else names[k]),rooms[flip^k]))
                           for k in range(2)]
            text=" ".join(links[p]for p in locations)
            definition=(term,names[side],rooms[flip^side]if variant!=2 else None)
            yield n,side,variant,text,messages,queries,definition


@lru_cache(None)
def deck():
    return tuple(z for j in range(24)for z in group(j))


def verify():
    data=deck()
    assert len(data)==144
    for j in range(0,144,3):
        p,q,r=data[j:j+3]
        assert [x[2]for x in (p,q,r)]==[0,1,2]
        assert p[:2]==q[:2]==r[:2]and p[4:6]==q[4:6]==r[4:6]
        words=lambda x:Counter(a.WORD.findall(x[3]))
        assert words(p)==words(q)
        name=p[6][1]
        assert words(p)[name]==2 and words(r)[name]==1
        assert sum((words(p)-words(r)).values())==1
        assert p[6][:2]==q[6][:2]==r[6][:2]
        assert p[6][2]!=q[6][2]and r[6][2]is None
        assert all(len(a.WORD.findall(t))<=52 for v in (p,q,r)for t in (v[3],*v[4],*v[5]))
        other=j+3 if not p[1]else j-3
        assert p[3]==data[other][3]and q[3]==data[other+1][3]
        assert p[4][0]!=data[other][4][0]and p[6][0]!=data[other][6][0]
        assert p[6][2]==data[other+1][6][2]
    assert len(set(row[3]for row in data))==96
    assert len(set((row[3],row[4][0])for row in data))==144
    assert not {v[3]for v in data}&{v[0][0]for v in b.deck()}
    print("RIVERBED",pin(data),len(data),"trials, 48 three-way sets, 24 opposed pairs")
    return pin(data)


def leakage():
    import quilt_cases as q
    import quiltr_cases as r
    held={x[3]for x in deck()}
    for i in (1,2,3):
        for mod in (q,r):
            lines={text for _,batch in mod.course(i)for cards,question,y,z in batch for text in (*cards,question)}
            assert not held&lines
            print(i,mod.__name__,"full account overlap",len(held&lines),"individual repeated requests",
                  sum(q in lines for _,_,_,_,messages,asks,_ in deck()for q in (*messages,*asks)))


if __name__=="__main__":
    verify()
    leakage()
