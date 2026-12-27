"""LIBRETTO. Examiner labels never enter the recurrent state."""
from pathlib import Path
import hashlib,random,sys,re
from collections import Counter
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stagecall_cases as sc
import promptbook_cases as pb
from stagecall_cases import pin,ITEMS
VIEWS=("words","halves","pieces","trace","read","alone")
GROUPS=("lesson","cue","fresh","change")
ARMS=("before","local","request")
LABELS=3*len(ITEMS)
assert LABELS==36


def words(line):return re.findall("[a-z]+",line.lower())


@lru_cache(None)
def cases():
    result=[]
    for j,(intro,roles,asks,_)in enumerate(pb.deck()):
        key=roles[0][0]
        for k in range(3):
            chosen=sc.NEEDS[key][k][(j//12+k)%3]
            label=ITEMS.index(key)*3+k
            result.append((j,"lesson"+str(k),"lesson",pb.COMMAND.replace("~",key)+"Focus on "+chosen+".",label))
        for b,(line,k)in zip(pb.BRANCH,asks,strict=True):
            if k<0:continue
            result.append((j,b,b.rstrip("012"),line,ITEMS.index(key)*3+k))
        r,l=result[-2:]
        assert Counter(words(r[3]))==Counter(words(l[3]))and r[4]!=l[4]
    assert len(result)==264 and all(0<=z[-1]<LABELS for z in result)
    return tuple(result)


def lessons(i):
    whole=hashlib.sha256()
    count=Counter()
    result=[]
    for t in range(1,sc.STEPS+1):
        group=sc.batch(i,t)
        whole.update(pin(group).encode("ascii"))
        for pos,history in enumerate(group[:4]):
            if pos==3 and t%2==0:continue
            line,answer,kind,role,_=history[-2]
            tool=role[0]
            assert kind==sc.c.TALE
            k,=[n for n,example in enumerate(sc.event.SCENES[tool].lessons)if all(v in answer for v in example)]
            assert any(s in line for s in sc.NEEDS[tool][k])
            count[tool,k]+=1
            result.append((history[:-2],line,ITEMS.index(tool)*3+k))
    assert len(result)==2240 and len(count)==LABELS
    held={z[3]for z in cases()}
    assert not held&{z[1]for z in result}
    return result,whole.hexdigest()


def shuffled(i,labels):
    changed=list(labels)
    rnd=random.Random(4151729+97*i)
    for idx in range(12):
        selected=[j for j,y in enumerate(labels)if y//3==idx]
        other=selected[:]
        rnd.shuffle(other)
        for j,k in zip(selected,other,strict=True):changed[j]=labels[k]
    assert Counter(changed)==Counter(labels) and labels!=changed
    return changed


def audit():
    assert pin(pb.deck())=="44fe56de8558e1de3a1c7d5bebcdd5f06117c08034a4bfa938270657cc49b9c0"
    print("LIBRETTO",pin(cases()),len({z[3]for z in cases()}),flush=True)
    for i in (1,2,3):
        samples,h=lessons(i)
        print(i,h,len(samples),len({a[1]for a in samples}),len(set(w for a in samples for w in words(a[1]))),
              pin(shuffled(i,[a[-1]for a in samples]))[:12],flush=True)


if __name__=="__main__":audit()
