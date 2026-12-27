"""OFFPRINT. Same messages and order with the intended active decisions."""
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import offprint_semantics as examiner
import crossfade_cases as before
from crossfade_cases import ARMS,COURSES,STEPS,LENGTHS,HELD,pin,KINDS,word,BATCH,old
from footlightsr_cases import topics,VERBS,RULES,MARKS,SAMPLE,TITLE,CANCEL,mark
import headline_cases as extended
PAIRED=("lines","period","after","easy","phrasing")


def directed(panel,rule,left,right,quoted,marked,bound):
    # An instruction for plain selects the sentence outside the marks.
    chosen=marked if quoted else 1-marked
    slots=[left,right]
    lines=[]
    for j,(prefix,subject)in enumerate(slots):
        line=prefix+("%"if j==chosen else "#")+"."
        if j==marked:line=bound[0]+line+bound[1]
        lines.append(line)
    lead=rule[quoted]+("."if panel=="period"else "")+"\n"if panel!="after"else ""
    tail="\n"+rule[quoted]+"."if panel=="after"else ""
    return mark(lead,"\n".join(lines),slots[chosen][1],slots[1-chosen][1],tail)


def group(r):
    x,y=topics(r)
    v,w=r.sample(VERBS,2)
    rule=r.choice(RULES)
    panel=r.choice(("lines","lines","period","after"))
    bound=r.choice(MARKS)
    return [directed(panel,rule,(v,x),(w,y),k,z,bound)
            for k in (0,1)for z in (0,1)]


def block(i,j):
    r=random.Random(1233907+129817*i+j*7703)
    before=old.block(i,j)[1]
    standard=r.sample([q for q in before if q[1]!=(0,)],10)+r.sample([q for q in before if q[1]==(0,)],6)
    active=group(r)+group(r)
    more=[]
    for k in range(2):
        x,y=topics(r)
        a,b=r.choice(MARKS)
        quote=a+r.choice(VERBS)+"%."+b
        cut=r.choice(active)
        more.extend([mark("",r.choice(SAMPLE).replace("@",quote),x,silent=True),
            mark("",r.choice(TITLE).replace("%",a+"%"+b),y),
            (cut[0]+r.choice(CANCEL),(0,),cut[2]),
            mark("","Use % for the story. "+a+r.choice(VERBS)+"#."+b+" That was only a quote.",x,y)])
    allrows=standard+active+more
    r.shuffle(allrows)
    return allrows


def audit_batch(i,j,new):
    previous=before.block(i,j)
    altered=0
    seen=set()
    for a,b in zip(previous,new,strict=True):
        assert a[0]==b[0]
        if a==b:
            assert a[0].count("\n")!=2 or a[1]==(0,)
        else:
            assert b[1]==a[2]and b[2]==a[1]
            seen.add(examiner.verify(*b))
            altered+=1
    assert altered==8 and len(new)==BATCH==32
    return seen


def correct(q):
    if q["panel"]not in PAIRED:return q.copy()
    v=dict(q,sites=q["rival"],rival=q["sites"])
    examiner.verify(v["line"],v["sites"],v["rival"])
    return v


@lru_cache(None)
def deck():return [correct(q)for q in before.deck()]


@lru_cache(None)
def crossing():return [correct(q)for q in extended.deck()]


def audit():
    examiner.test()
    held=deck()
    assert len(held)==sum(LENGTHS)and sum(q["panel"]in PAIRED for q in held)==960
    words={examiner.verify(q["line"],q["sites"],q["rival"])for q in held if q["panel"]in PAIRED}
    assert len(words)==48
    held_lines={z["line"]for z in held+crossing()}
    print("OFFPRINT",pin(held),pin(crossing()),flush=True)
    for i in (1,2,3):
        mats=[]
        observed=set()
        for j in range(1,STEPS+1):
            batch=block(i,j)
            observed.update(audit_batch(i,j,batch))
            assert not held_lines&{z[0]for z in batch}
            mats.append(batch)
        assert len(observed)==24
        print("OFFPRINT",i,pin(mats),flush=True)


if __name__=="__main__":audit()
