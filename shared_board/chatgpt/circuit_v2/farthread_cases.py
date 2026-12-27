"""Which requested pairs have instruction-independent local evidence? No checkpoint needed."""
from pathlib import Path
import sys,re
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as case
from patchwork_cases import pin

PAIRED=("choose","side","able")
ARMS=("local","long")
KINDS=("new","fresh","bridged")
PADDING=(" The two words you must use are ", " Consider the following pair of words. ",
         " Read both words before you decide. ", " Please consider the two possibilities. ")
CHOICES=(("first","second"),("first","last"))
SEP=(",", " then", " and")
SALT=9209571


def parts(text):
    # Verify the mirror against Surface.parse whenever loading a real model.
    words=list(re.finditer("[A-Za-z]+",text))
    assert 1<=len(words)<=52
    return [(q.group(),(float(q.group()[0].isupper()),min(len(q.group()),16)/16,
                        float(j==0 or text[:q.start()].rstrip().endswith((".","!","?"))),
                        float(j==len(words)-1),float(text[q.end():q.end()+1]in (".","!")),
                        float(text[q.end():q.end()+1]=="?"),float(text[q.end():q.end()+1]==",")))
            for j,q in enumerate(words)]


def offset(text,word):
    w=[x for x,_ in parts(text)]
    assert w.count(word)==1
    return w.index(word)


def window(x,t):
    return tuple(([None]*2+x+[None]*2)[t:t+5])


def controls(i):
    """Same known directional modifiers, held combinations. Zero and long separation."""
    import random
    g=random.Random(SALT+4621*i)
    result=[]
    for j in range(24):
        names=g.sample((case.c.d.FRESH[1] if j%2 else case.c.d.q.THINGS),2)
        order=g.sample(range(2),2)
        directions=CHOICES[(j//2)%2]
        fav=SEP[(j//4)%3]
        prefix=PADDING[(j//3)%4]
        for option in order:
            item=directions[option]
            pair=names[0]+fav+" "+names[1]+"."
            text=("Give the "+item+" word."+prefix+pair if j<12
                  else pair+PADDING[3]+"Give the "+item+" word.")
            result.append(("choose",text,names[option]))
    return result


def deck(i):
    rows=case.test(i)
    assert tuple(rows)==KINDS[:2]
    return {**rows,"bridged":controls(i)}


def same(a,b):
    kind,x,w=a
    task,y,v=b
    assert kind==task and kind in PAIRED and w and v and v!=w
    return all(window(parts(x),offset(x,t))==window(parts(y),offset(y,t))for t in (w,v))


def rows(i):
    for panel,group in deck(i).items():
        for j in range(0,len(group),2):
            a,b=group[j:j+2]
            assert a[0]==b[0]
            if a[0]in PAIRED:
                yield (panel,j,a,b,int(same(a,b)))


def check():
    for i in (1,2,3):
        z=Counter((panel,a[0],flag)for panel,j,a,b,flag in rows(i))
        assert sum(z.values())==96 and z["bridged","choose",1]==24
        print(i,case.pin(deck(i)),[(p,k,z[p,k,1])for p in KINDS for k in PAIRED if p!="bridged"or k=="choose"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
