"""ARCHWAY. An explicit physical question. No network, downloaded material or weights."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys,random,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import viaductr_cases as s
import brocade_cases as b
from viaductr_cases import pin
FAMILIES=("rc","gru")
MODES=("one","two","six","fixed","learn","shuffled")
STYLES=("familiar","reworded")
DEPTHS=tuple(range(1,7))
N=24
PER=32
COUNT=128
STEPS=1024
WORD=re.compile(r"[A-Za-z]+")
START=5671987
LESSON=2048991
FORMS=(
 ("Where is the ~? Give the {0} place.","first","last"),
 ("Follow the ~. Name the {0} location.","first","last"),
 ("Start at the ~. Tell me the {0} place.","first","final"),
 ("For the ~ give the {0} place.","nearest","outermost"),
 ("For the ~ I need the {0}, not the {1} location.","immediate","final"),
 ("Give the {0} location of the ~, not the {1}.","first","last"),
 ("Tell me the {0} place for the ~. Skip the {1} one.","first","last"),
 ("Give the {0} place around the ~.","immediate","outermost"),
 ("Find the {0} stop for the ~.","first","last"),
 ("Give just the {0} step for the ~.","first","final"),
 ("Take the ~. Answer with the {0} container.","nearest","outermost"),
 ("Which location is {0} for the ~?","first","last"))
BLIND=(
 ("The ~ is my starting point. Which place comes {0}?","first","last"),
 ("I want the {0} location for the ~. Ignore the {1}.","first","last"),
 ("Trace the ~ for me and give me its {0} stop.","first","final"),
 ("Say the {0} container that the ~ is in.","nearest","outermost"),
 ("Tell me where the ~ is. Just the {0} link please.","first","last"),
 ("Ignore the {1} stop. What is the {0} stop for the ~?","first","last"),
 ("As for the ~, I only care about the {0} place.","immediate","final"),
 ("For the ~ please name the {0} layer of containment.","nearest","outermost"))
CANCEL=(" Actually do not reply."," Never mind, say nothing."," No answer please.",
        " Wait. Do not answer."," I changed my mind. Stay silent."," No, cancel that.")
DENY=(" Stop there, don't reply."," That was just an example. Stay quiet.",
      " No. I withdraw my question. Say nothing."," Wait, please leave that unanswered.")
GUEST="duri bova perin gari hako mila tebi volu joro xeto lufi vemu".split()


def ask(template,item,deep):
    prompt,x,y=template
    return prompt.replace("~",item).format(*((y,x)if deep else (x,y)))


def scene(d,j,lesson=False):
    assert d in DEPTHS
    r=random.Random((LESSON if lesson else START)+131*j+43781*d)
    if lesson:
        assert d<=3
        a=r.sample(s.EDUCATION+s.MEANINGS,2*d+2)
        steps=list(zip(a[::2],a[1::2],strict=True))
    else:
        start=r.sample(s.old.STAGES[0]+s.FRESH,2)
        finish=r.sample(s.PLACES+s.old.ENDS,2)
        mid=r.sample(s.INTER+s.old.ALIAS,2*(d-1))
        steps=[start,*list(zip(mid[::2],mid[1::2],strict=True)),finish]
    route=[r.randrange(2)for _ in range(d)]
    order=r.sample(range(2*d),2*d)
    worlds=[]
    for toggle in range(2):
        branch=route.copy()
        branch[j%d]^=toggle
        links=[(steps[t][h],steps[t+1][h^branch[t]])for t in range(d)for h in (0,1)]
        paths=[]
        for word in steps[0]:
            p=[word]
            for _ in range(d):p.append(dict(links)[p[-1]])
            paths.append(tuple(p))
        cards=tuple(s.old.prompts([links[k]for k in order],"in"))
        worlds.append((cards,tuple(paths)))
    assert worlds[0][1][0][-1]==worlds[1][1][1][-1]
    assert Counter(WORD.findall(" ".join(worlds[0][0])))==Counter(WORD.findall(" ".join(worlds[1][0])))
    return tuple(worlds)


def position(q,item):
    w=WORD.findall(q)
    assert w.count(item)==1
    return w.index(item)


def ordinary(r,j,training):
    items=s.EDUCATION if training else b.ITEMS
    noun=r.choice(items)
    if j%4==0:return r.choice(b.CHATS[:5]if training else b.CHATS[5:])[0]
    kind=("","holder","place","story")[j%4]
    return r.choice(b.ASK[kind]if training else b.HELD[kind]).replace("~",noun)


def study(i,t):
    r=random.Random(1498223+271*i+5897*t)
    batch=[]
    for k in range(8):
        d=1+(t+k)%3
        facts,paths=scene(d,3000*i+8*t+k,True)[r.randrange(2)]
        source=paths[r.randrange(2)][0]
        prompt=r.choice(FORMS)
        q=[ask(prompt,source,h)for h in range(2)]
        silence=r.choice(q)+r.choice(CANCEL)if k%2 else r.choice(facts)
        earlier=ordinary(r,t*8+k,True)
        batch.append((facts,source,d,((q[0],2,position(q[0],source)),
                (q[1],3,position(q[1],source)),(silence,1,-1),(earlier,0,-1))))
    return batch


@lru_cache(maxsize=None)
def block(d):
    r=random.Random(2867153+d)
    trials=[]
    for j in range(N):
        scenes=scene(d,j)
        form=FORMS[(j+3*d)%len(FORMS)]
        unseen=BLIND[(j+5*d)%len(BLIND)]
        phrase=DENY[j%len(DENY)]
        earlier=(ordinary(r,j*2,False),ordinary(r,j*2+1,False))
        for side,(cards,paths) in enumerate(scenes):
            for who,route in enumerate(paths):
                questions=tuple(ask(v,route[0],depth)for v in (form,unseen)for depth in (0,1))
                cancel=questions[(j+who)%4]+phrase
                unknown=ask(unseen,GUEST[(j+who)%len(GUEST)],j%2)
                trials.append((cards,questions,route,cancel,unknown,earlier[who]))
    return tuple(trials)


def manifest():
    return pin([block(d)for d in DEPTHS])


def check():
    assert not s.words()&s.holdout() and not set(GUEST)&(s.words()|s.holdout())
    assert all(len(block(d))==96 for d in DEPTHS)
    assert not set(f[0]for f in BLIND)&set(f[0]for f in FORMS)
    for d in DEPTHS:
        for k,(cards,q,path,cancel,empty,other)in enumerate(block(d)):
            assert len(path)==d+1 and set(path)<=s.holdout()
            assert len(set(q))==4
            twin=block(d)[k^2]
            assert q==twin[1]and path[-1]!=twin[2][-1]
            assert path[0]!=block(d)[k^1][2][0]and cards==block(d)[k^1][0]
            assert all(0<=position(line,path[0])<52 for line in q)
            assert all(len(WORD.findall(x))<=52 for x in (*cards,*q,cancel,empty,other))
    print("ARCHWAY",manifest())
    for i in (1,2,3):
        course=[study(i,t)for t in range(COUNT)]
        assert all(len(x)==8 and all(d<=3 and item in s.words()for _,item,d,_ in x)for x in course)
        print(i,pin(course))


if __name__=="__main__":check()
