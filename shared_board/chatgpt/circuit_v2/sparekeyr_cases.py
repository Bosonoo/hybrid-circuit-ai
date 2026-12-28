"""SPAREKEYR. Same words and answers, move the demonstration across a turn boundary."""
from pathlib import Path
import sys,random,re,hashlib
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchplate_cases as c
from switchplate_cases import pin,STEPS
from foundry_cases import EVENTS,deck

WAIT=("Hold your reply.","Please listen for now.","Wait for my question.","Keep listening.")
LEAD=("Listen closely.","Right then.","Now please.","One thing.")
ORDERS=("joint","apart")


def split(text):
    # Course construction only. Find the end of the second demonstration by its effect.
    hits=sorted(text.index(v.result+".")+len(v.result)+1 for v in EVENTS if v.result+"."in text)
    assert len(hits)==2 and text[hits[1]]==" "
    return text[:hits[1]],text[hits[1]+1:]


def course(i,j):
    rng=random.Random(2810091+347*i+47*j)
    old=c.sample(i,j,"guide")
    pair={k:[(m[0],m[1])for m in old]for k in ORDERS}
    for m in old[:4]:
        text,role=m[:2]
        prefix,ask=split(text)
        wait=rng.choice(WAIT)
        cue=rng.choice(LEAD)+" "+ask
        pair["joint"].extend(((wait,2),(prefix+" "+cue,role)))
        pair["apart"].extend(((prefix+" "+wait,2),(cue,role)))
    return pair


def verify(i):
    excluded={m for row in deck()for lines in row[8].values()for m in lines}
    sums={k:hashlib.sha256()for k in ORDERS}
    stat=Counter()
    maxlen=0;fresh=set()
    for j in range(1,STEPS+1):
        packet=course(i,j)
        for k,data in packet.items():
            assert len(data)==22 and not any(text in excluded for text,_ in data)
            for text,role in data:
                n=len(re.findall("[A-Za-z]+",text))
                maxlen=max(maxlen,n)
                assert 0<n<=52,(i,j,n)
            sums[k].update(pin(data).encode("ascii"))
        assert packet["joint"][:14]==packet["apart"][:14]
        assert [v for _,v in packet["joint"]]==[v for _,v in packet["apart"]]
        for first in (14,16,18,20):
            def bag(k):return Counter(" ".join(q for q,_ in packet[k][first:first+2]).split())
            assert bag("joint")==bag("apart")
            fresh.add(packet["apart"][first+1][0])
        stat.update(v for _,v in packet["joint"])
    assert stat=={0:6400,1:4480,2:3200}
    return tuple(v.hexdigest()for v in sums.values()),len(fresh),maxlen


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in (1,2,3):print(i,*verify(i),flush=True)
