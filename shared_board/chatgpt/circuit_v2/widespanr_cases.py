"""WIDESPANR. Keep the actual words and examples fixed. Move the intervening phrase."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import re,random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_cases as old
from switchplate_cases import ANCHORS,OBJECTS,EVENTS,STEPS,pin,world,labels
from loom_cell import Surface
import widespan_cases as exam
import wordfront_cases as cross
import switchplate_fit as course
PATTERN=re.compile("[A-Za-z]+")
CONDITIONS=("close","span")
ARMS=("local","localwide","shared","sharedwide")
DEPTH={"local":False,"localwide":False,"shared":True,"sharedwide":True}
WEIGHTS={"local":904,"localwide":904,"shared":8232,"sharedwide":8232}
GAPS=(
 (3,"",""),
 (2,"I used the ~. Soon @.","I used the ~. ^ soon."),
 (2,"I tapped the ~. Instantly @.","I tapped the ~. ^ instantly."),
 (4,"I promptly used the ~ and @.","I used the ~ and promptly @."),
 (4,"I swiftly pushed the ~, and @.","I pushed the ~, and swiftly @."),
 (5,"Before long I used the ~, and @.","I used the ~, and before long @."),
 (5,"Just then I tapped the ~, and @.","I tapped the ~, and just then @."),
 (6,"After a while I pushed the ~, and @.","I pushed the ~, and after a while @."),
 (6,"One moment later I hit the ~, and @.","I hit the ~, and one moment later @."))
# Only the three-site lesson uses the original close wording.


def render(shape,tool,meaning):
    x=EVENTS[ANCHORS.index(meaning)].result
    return shape.replace("~",tool).replace("@",x).replace("^",x.capitalize())


def digits(item):
    v=PATTERN.findall(item.lower())
    return Counter(v)


def change(turn,choice,span):
    text,reply,kind,who,unused=turn
    if choice==0:return labels(turn)
    head,=[v for v in world.LINES if text.startswith(v+" ")]
    tail=text[len(head)+1:]
    v=PATTERN.findall(text.lower())
    pair=[q for q in v if q in OBJECTS][:2]
    names=[q for q in v if q in ANCHORS][:2]
    parts=[head]
    for tool,word in zip(pair,names,strict=True):
        seen,=[u for u in (render(t,tool,word)for t in world.TOUCH)if tail.startswith(u)]
        tail=tail[len(seen)+1:]
        parts.append(render(GAPS[choice][1+int(span)],tool,word))
    words=" ".join((*parts,tail))
    if sum(digits(words).values())>52:return None
    z=labels((words,reply,kind,who,unused))
    assert all(n-t==(GAPS[choice][0]if span else 3)for n,t in z[-1])
    return z


def packets(i,j):
    key=random.Random(2813117+31013*i+73*j)
    batch=world.batch(i,j,"vary")
    old_labels=[labels(z[1])for z in batch[:4]]
    other=[batch[m][0][0]for m in (0,2)]
    other.extend(v[-1][0]for v in batch[:4])
    other.extend(v[(j//8+n)%len(v)][0]for n,v in enumerate(batch[4:]))
    other=[(u,0,-1,-1,[])for u in other]
    assert len(other)==10
    pairs=[[],[]]
    # Identical demos for the two goals of a matched pair, even after the length check.
    for m in (0,2):
        pick=0 if key.random()<.20 else key.randrange(1,len(GAPS))
        if any(change(b[1],pick,True)is None for b in batch[m:m+2]):pick=0
        for b in batch[m:m+2]:
            a,w=[change(b[1],pick,p)for p in (False,True)]
            assert a and w and a[1]==w[1]and digits(a[0])==digits(w[0])
            pairs[0].append(a);pairs[1].append(w)
    return (old_labels+other,pairs[0]+other,pairs[1]+other)


@lru_cache(None)
def plan(i):
    assert i in (1,2,3)
    old0=course.hashlib.sha256()
    seen={exam.prompts(j)[p]for j in range(48,96)for p in exam.PANELS}
    seen.update(cross.prompt(j,p,t)for j in range(48,96)for p in cross.PANELS for t in (0,1))
    digests=[[],[]]
    gaps=Counter()
    total=0
    for j in range(1,STEPS+1):
        parent,x,y=packets(i,j)
        old0.update(pin(parent).encode("ascii"))
        assert len(x)==len(y)==14
        for u,v in zip(x,y,strict=True):
            assert len(Surface.parse(u[0]))==len(Surface.parse(v[0]))
            total+=len(Surface.parse(v[0]))
            if u[1]:
                assert v[0]not in seen and u[0]not in seen
                assert all(a-b==3 for a,b in u[-1])
                gaps.update([a-b for a,b in v[-1]])
        for c,v in enumerate((x,y)):digests[c].append(pin(v))
    assert old0.hexdigest()==course.PINS[i-1][1]
    assert set(gaps)==set(range(2,7))and sum(gaps.values())==5120
    return dict(source=old0.hexdigest(),close=pin(digests[0]),span=pin(digests[1]),words=total,
            **{"gap"+str(k):gaps[k]for k in range(2,7)})


if __name__=="__main__":
    course.setup()
    for i in (1,2,3):print(i,plan(i),flush=True)
