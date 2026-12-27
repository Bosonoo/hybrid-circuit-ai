"""KEYSTONE. One explicit sentence in practice, same words in opposite temporal positions."""
from pathlib import Path
from collections import Counter
import hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quarry_cases as q
from quarry_cases import p,Lexicon,STEPS,pin,TALE,ITEMS,story
ARMS=("after","before")
DEPTH=dict.fromkeys(ARMS,12)
SENTENCE="* had the ~."


def exchange(req,before):
    prompt,reply,kind,roles,updates=req
    assert kind==TALE
    key=roles[0]
    phrase,=[v[0]for v in q.LESSONS[0][key]if all(z in reply for z in v)]
    assert reply.count(phrase)==1 and SENTENCE not in reply
    order=(SENTENCE,phrase)if before else(phrase,SENTENCE)
    swapped=reply.replace(phrase," ".join(order))
    return (prompt,swapped,kind,roles,updates)


def make(i,j):
    rows=p.train(i,j,"mixed")
    pos,request=story(rows)
    arms=[]
    for arm in ARMS:
        sample=rows.copy()
        for k in (0,1):
            group=list(sample[k])
            group[pos]=exchange(group[pos],arm=="before")
            sample[k]=tuple(group)
        arms.append(sample)
    return arms


def training(i,j,lex,arm):
    a=ARMS.index(arm)
    batch=make(i,j)[a]
    coded=[lex.package(seq)for seq in batch]
    size=((max(len(r[0])for r in coded)+31)//32)*32
    assert size<=320
    return batch,coded,size


def digest(i,lex):
    measured=[Counter(),Counter()]
    courses=[hashlib.sha256(),hashlib.sha256()]
    codes=[hashlib.sha256(),hashlib.sha256()]
    prompts=hashlib.sha256()
    scenes=Counter()
    for j in range(1,STEPS+1):
        base=p.train(i,j,"mixed")
        pos,req=story(base)
        obj=req[3][0]
        choice,=[k for k,v in enumerate(q.LESSONS[0][obj])if all(s in req[1]for s in v)]
        scenes[obj,choice]+=1
        prompts.update(pin([[q[0]for q in visit]for visit in base]).encode())
        pair=[]
        for n,arm in enumerate(ARMS):
            batch,code,size=training(i,j,lex,arm)
            assert [[t[0]for t in visit]for visit in batch]==[[t[0]for t in visit]for visit in base]
            assert batch[2:]==base[2:]
            courses[n].update(pin(batch).encode("ascii"))
            tally=measured[n]
            for k,(x,y,g,links)in enumerate(code):
                codes[n].update(pin([x,y,g,links]).encode("ascii"))
                tally["live"]+=len(x)
                tally["ticks"]+=size
                tally["pieces"]+=sum(t>=0 for t in y)
                tally["role"]+=sum(t>=2 for t in g)
                tally["peak"]=max(tally["peak"],len(x))
                if k<2:
                    line=batch[k][pos]
                    assert line[1].replace(SENTENCE+" ","")==base[k][pos][1]
                    assert line[2:]==base[k][pos][2:]
                    words=lex.pieces(line)[0]
                    assert len(words)<=128
                    tally["story"]+=len(words)
                    tally["longest"]=max(tally["longest"],len(words))
            pair.append(code)
        for idx,(a,b)in enumerate(zip(*pair,strict=True)):
            assert all(Counter(u)==Counter(v)for u,v in zip(a,b,strict=True)),(i,j,idx)
            assert a[3]==b[3]
            assert Counter(zip(*a[1:],strict=True))==Counter(zip(*b[1:],strict=True))
    assert len(scenes)==36 and measured[0]==measured[1]
    print(i,dict(measured[0]),"incident pairs",min(scenes.values()),max(scenes.values()))
    print("inputs",prompts.hexdigest(),pin(sorted(scenes.items())))
    for cs,stream in zip(courses,codes,strict=True):print(cs.hexdigest(),stream.hexdigest())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):digest(i,Lexicon(Path(sys.argv[1]),i))
