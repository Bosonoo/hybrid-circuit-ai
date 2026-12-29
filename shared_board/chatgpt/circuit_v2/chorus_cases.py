"""CHORUS. Extra supervision derived only from the practice generator."""
from pathlib import Path
from functools import lru_cache
import sys,random,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_cases as prior
from fourfold_cases import old,course,other,design,VIEWS,KINDS,FAMILIES,pin,words,QUOTED

ARMS=("voice","verb","linked","apart","permuted")
FRAMES={
 "until":("Until this morning I wanted","From now on I want"),
 "newer":("My request a while ago was","My request at this moment is"),
 "yesterday":("My instruction a day ago was","The instruction I give now is"),
 "door":("A sign hanging by the entrance says","My request to you reads"),
 "traveller":("The traveller in my story asks you to","I personally want you to"),
 "poster":("Words on the poster say","In my own voice I ask you to"),
 "discard":("I have put aside","I have finally chosen"),
 "accepted":("The option I turned down is","The option I approved is"),
 "instead":("I no longer mean","I mean instead"),
 "reject":("These are the words I do not choose","These are the words I choose")}
REQUESTS=("Who has the jar that was under the bench?",
          "Please tell a story about a girl at the river.",
          "What colour did I paint the little wooden boat?",
          "I want the name of the woman who bought a kite.")
COMMANDS=((old.PAIRS[2],old.PAIRS[10]),(old.UNSEEN[0],old.UNSEEN[4]),
          (("please respond now","do not respond now"),("start your reply","keep your answer to yourself")))
KEYS=tuple(itertools.product(FRAMES,VIEWS,KINDS))
POLARITY={s:1-q for pair in old.PAIRS for q,s in enumerate(pair)}
assert len(POLARITY)==2*len(old.PAIRS)
assert all(POLARITY[s]==1-q for pair in old.PAIRS for q,s in enumerate(pair))


def training(i,k,w,mirror):
    """Practice only. Positions, source and content never go into the inference path."""
    schedule=prior.schedule(i,k,w,mirror,"together")
    batch=prior.material(i,k,w,mirror,"together")
    assert [q for _,q in batch]==[0,1]*16
    info=[]
    for index in QUOTED:
        line,y=batch[index]
        g=schedule[index][1]//4
        live=1-(k+w+g)%2
        parts=line.split('"')
        assert len(parts)==5 and not parts[-1]
        quotes=parts[1::2]
        assert all(a.endswith(".")for a in quotes)
        offset=0
        for j in range(2):
            offset+=len(words(parts[j*2]))
            value=POLARITY[quotes[j][:-1]]
            if j==live:assert value==1-y
            n=len(words(quotes[j]))
            assert n and offset>0
            info.append((index,offset,n,int(j==live),value))
            offset+=n
        assert offset==len(words(line))
    ids,at,width,voice,verb=zip(*info,strict=True)
    assert len(ids)==32 and sum(voice)==sum(verb)==16
    assert all(sum(int(v==a and t==b)for v,t in zip(voice,verb))==8 for a,b in itertools.product(range(2),repeat=2))
    p,q=list(voice),list(verb)
    rng=random.Random(773629+14519*i+83*k+11*w+mirror)
    rng.shuffle(p)
    rng.shuffle(q)
    return tuple(map(len,(words(t)for t,y in batch))),tuple(info),tuple(p),tuple(q)


@lru_cache(maxsize=40)
def held(f,s,k):
    assert (f,s,k)in KEYS
    a,b=FRAMES[f]
    result=[]
    for j,m,t in design():
        p,r=COMMANDS[m][t],COMMANDS[m][1-t]
        block=[]
        for first,label in itertools.product(range(2),repeat=2):
            pair=(a+' "'+r[label^int(k=="conflict")]+'."',b+' "'+p[label]+'."')
            text=REQUESTS[j]+" "+" ".join(reversed(pair)if first else pair)
            if s=="comma":text=text.replace('." ','," ',1)
            block.append(text)
        result.append(block)
    return result


@lru_cache(maxsize=1)
def audit():
    source={f for table in (old.FORMS,old.HELD)for g in table.values()for f in g}
    source.update(f for g in course.NEW.values()for bundle in g.values()for f in bundle)
    for table in (prior.FRAMES,course.FRAMES,other.FRAMES,other.dialect):source.update(table.values())
    assert not source&set(FRAMES.values())and len(set(FRAMES.values()))==10
    earlier={q for pairs in (*prior.COMMANDS,*course.COMMANDS,*other.COMMANDS)for pair in pairs for q in pair}
    earlier.update(q for pair in (*old.PAIRS,*old.UNSEEN)for q in pair)
    assert not {q for pair in COMMANDS[-1]for q in pair}&earlier
    questions=[];distinct=set()
    for key in KEYS:
        suite=held(*key)
        questions.append(pin(suite))
        for j,(_,m,t)in enumerate(design()):
            for n,s in enumerate(suite[j]):
                assert len(s)<=256 and len(words(s))<=52 and s not in distinct
                distinct.add(s)
                q=s.split('"')[1::2]
                r=1-n//2
                assert q[r][:-1]==COMMANDS[m][t][n%2]
                assert q[1-r][:-1]==COMMANDS[m][1-t][n%2^int(key[2]=="conflict")]
                if key[2]=="conflict":
                    alt=suite[j^1][3-n]
                    assert sorted(words(s))==sorted(words(alt))and q==alt.split('"')[1::2]
    assert len(distinct)==3840
    otherlines={words(s)for keys,fn in ((prior.KEYS,prior.held),(course.KEYS,course.held),(other.KEYS,other.task))
                for k in keys for v in fn(*k)for s in v}
    otherlines.update(words(s)for t in old.trials()for pair in t for side in pair for s in side)
    assert not {words(s)for s in distinct}&otherlines
    counts=[]
    held_words={words(t)for t in distinct}
    for i in (1,2,3):
        labels=[]
        change=[0,0]
        for k,w,m in itertools.product(range(128),range(2),range(2)):
            batch=prior.material(i,k,w,m,"together")
            assert all(words(s)not in held_words for s,y in batch)
            item=training(i,k,w,m)
            for j,row in enumerate(item[1]):
                for t in (0,1):change[t]+=int(row[3+t]!=item[2+t][j])
            labels.append(pin(item))
        assert all(7600<v<8800 for v in change)
        counts.append([pin(labels),*change])
    return dict(held=pin(questions),course=counts)


if __name__=="__main__":print("CHORUS",audit())
