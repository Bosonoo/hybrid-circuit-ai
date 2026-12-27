"""QUARRY. Practice-only, paired course construction. No weights or Torch required."""
from pathlib import Path
from collections import defaultdict,Counter
import random,sys,re,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import patchwork_cases as p
import brocade_events as old
import quarry_tales as new
from brocade_verify import Lexicon,STEPS
from brocade_cases import pin,TALE,ITEMS
from functools import lru_cache

ARMS=("late","early","latewide","earlywide")
DEPTH=dict(zip(ARMS,(12,3,12,3)))
BOTH=("compact","wide")
LESSONS=({k:t.lessons for k,t in old.SCENES.items()},new.LESSONS)
STORIES=640
CUES=("need","use","effect")
FROZEN=94502771


def check_data():
    assert tuple(new.LESSONS)==ITEMS
    flat=[x for v in new.LESSONS.values()for x in v]
    assert len(flat)==528 and all(len(x)==3 for x in flat)
    for j in range(3):
        assert len({x[j]for x in flat})==528
    for k in ITEMS:
        assert len(new.LESSONS[k])==44
        held=old.SCENES[k].objective
        for scene in new.LESSONS[k]:
            line=" ".join(scene)
            assert held not in line and line.count("~")==1 and not re.search("[*+@]",line)
            assert scene[1].count("~")==1 and scene[1][0].islower()
            assert all(scene[j][0].isupper()and scene[j].endswith(".")for j in (0,2))
            assert not ("  "in line or "|"in line)


def story(batch):
    a,b=([j for j,row in enumerate(xs)if row[2]==TALE]for xs in batch[:2])
    assert len(a)==1 and a==b
    x=batch[0][a[0]]
    y=batch[1][a[0]]
    assert x[:3]==y[:3]and x[3][0]==y[3][0]
    return a[0],x


def swap(req,triple):
    q,a,t,f,c=req
    old_event,=[e for e in LESSONS[0][f[0]]if all(x in a for x in e)]
    for x,y in zip(old_event,triple,strict=True):
        assert a.count(x)==1
        a=a.replace(x,y)
    return q,a,t,f,c


def choices(i,lex):
    # Compact is the original PATCHWORK Mixed course exactly. The only
    # difference in Wide is which three incident fragments enter each tale.
    # One full cycle of 44 per object before repeating any. Keep each choice
    # the same on both sides of an assignment pair.
    assert i in (1,2,3)
    rnd=random.Random(FROZEN+i*3721)
    loc=defaultdict(list)
    info=[]
    for j in range(1,STEPS+1):
        batch=p.train(i,j,"mixed")
        at,ask=story(batch)
        loc[ask[3][0]].append(j)
        info.append(ask)
    schedule={}
    swaps=[]
    gap=0
    for obj in ITEMS:
        indices=loc[obj]
        size=len(indices)
        narrow,wide=[q[obj]for q in LESSONS]
        # The cost difference cancels the scene wrapper and all role names.
        # Verify that again from complete sequences in digest().
        table=[len(lex.pieces(swap(info[indices[0]-1],e))[0])for e in narrow+wide]
        assert 0<size<88 and len(wide)==44
        order=[]
        while len(order)<size:order.extend(rnd.sample(range(44),44))
        for n,j in enumerate(indices):
            a,=[v for v,triple in enumerate(narrow)if all(t in info[j-1][1]for t in triple)]
            b=order[n]
            schedule[j]=(obj,a,b)
            gap+=table[a]-table[3+b]
        # Choose which items fill the last partial cycle. Each possible
        # replacement is disjoint, with no duplicates within a cycle.
        last=(size//44)*44
        before=sorted(range(last,size),key=lambda n:table[3+order[n]])
        after=sorted(range(size,len(order)),key=lambda n:table[3+order[n]],reverse=True)
        swaps.append((indices,before,after,table,order))
    if gap:
        blocks=swaps
        swaps=[]
        for indices,before,after,table,order in blocks:
            if gap<0:
                before=before[::-1]
                after=after[::-1]
            for x,y in zip(before,after):
                swaps.append((indices[x],table[3+order[y]]-table[3+order[x]],order[y]))
        # Minimum number of changes from a random no-replacement order.
        # A signed offset counts real pieces, never padding or stop codes.
        rnd.shuffle(swaps)
        best={0:()}
        for j,diff,b in swaps:
            for u,chain in list(best.items()):
                if u+diff not in best or len(chain)+1<len(best[u+diff]):
                    best[u+diff]=(*chain,(j,b))
        assert gap in best,(gap,min(best),max(best))
        for j,b in best[gap]:
            schedule[j]=(*schedule[j][:2],b)
    return schedule


def make(i,j,lex,schedule):
    rows=p.train(i,j,"mixed")
    pos,req=story(rows)
    obj,a,b=schedule[j]
    assert req[3][0]==obj
    def replace(triple):
        out=rows.copy()
        for k in (0,1):
            item=list(out[k])
            item[pos]=swap(item[pos],triple)
            out[k]=tuple(item)
        return out
    assert replace(LESSONS[0][obj][a])==rows
    return [rows,replace(LESSONS[1][obj][b])]


@lru_cache(maxsize=2)
def order(i,lex):
    check_data()
    return choices(i,lex)


def training(i,j,lex,arm):
    assert arm in ARMS and 1<=j<=STEPS
    courses=make(i,j,lex,order(i,lex))
    packs=[[lex.package(row)for row in batch]for batch in courses]
    w=int(arm.endswith("wide"))
    top=max(len(row[0])for batch in packs for row in batch)
    size=32*((top+31)//32)
    assert size<=288,(i,j,size)
    return courses[w],packs[w],size


def digest(i,lex):
    schedule=order(i,lex)
    report=[]
    for wide in (0,1):
        tally=Counter()
        count=Counter()
        real=Counter()
        course=hashlib.sha256()
        codes=hashlib.sha256()
        words=set()
        questions=[]
        wraps=[]
        for j in range(1,STEPS+1):
            obj,a,b=schedule[j]
            lid=(a,b)[wide]
            count[obj,lid]+=1
            deck,encoded,size=training(i,j,lex,ARMS[wide*2])
            at,ask=story(deck)
            incident=LESSONS[wide][obj][lid]
            wrapper=ask[1]
            for n,piece in enumerate(incident):wrapper=wrapper.replace(piece,"#"+str(n))
            wraps.append(wrapper)
            questions.append([[row[0]for row in history]for history in deck])
            course.update(pin(deck).encode("ascii"))
            for n,(x,y,g,links)in enumerate(encoded):
                codes.update(pin([x,y,g,links]).encode("ascii"))
                tally["live"]+=len(x)
                tally["ticks"]+=size
                tally["pieces"]+=sum(t>=0 for t in y)
                tally["role"]+=sum(t>=2 for t in g)
                tally["stop"]+=y.count(3)
                tally["peak"]=max(tally["peak"],len(x))
                if n<2:
                    sub=lex.pieces(deck[n][at])[0]
                    assert len(sub)<=128
                    tally["story"]+=len(sub)
                    words.update(sub)
                    real[obj]+=len(sub)
        assert len(count)==(36 if not wide else sum(min(sum(q==obj for q,_,_ in schedule.values()),44)for obj in ITEMS))
        assert min(count.values())>=1 and (not wide or max(count.values())<=2)
        report.append(dict(seed=i,course=BOTH[wide],**tally,unique=len(count),vocab=len(words),
               least=min(count.values()),most=max(count.values()),speakers=pin(wraps),inputs=pin(questions),
               draws=pin(sorted(count.items())),sample=course.hexdigest(),coded=codes.hexdigest()))
    for k in ("live","ticks","pieces","role","stop","story","inputs","speakers"):
        assert report[0][k]==report[1][k],(i,k,report[0][k],report[1][k])
    return report


def build(home):
    check_data()
    for i in range(1,4):
        for r in digest(i,Lexicon(home,i)):
            print(i,r["course"],*[r[k]for k in ("live","ticks","pieces","role","story","peak","unique","least","most")])
            print(r["sample"],r["coded"],flush=True)


if __name__=="__main__":build(Path(sys.argv[1]))
