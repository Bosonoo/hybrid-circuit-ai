"""PARAPHRASE. Matched exposures for the read projection. Labels for the examiner only."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import dovetail_cases as base

# Same eight sets of supplementary question frames as the DOVETAILR lesson.
# Use only the literal questions. Do not transfer DOVETAILR weights.
ASK=(
 ("Who had the {x} to begin with?","Who now owns the {x}?","Who kept their own {y}?"),
 ("Who let the {x} go?","Who got hold of the {x}?","Who hung on to the {y}?"),
 ("Who gave away a {x}?","Who received a {x}?","Who held the {y} all along?"),
 ("Who was holding the {x} before?","Who ended with the {x}?","Whose {y} stayed in place?"),
 ("Which one handed the {x} over?","Who got a {x}?","Who still holds their {y}?"),
 ("Who gave a {x} to someone?","Who came away with a {x}?","Who had the same {y} throughout?"),
 ("Which person passed the {x}?","Who holds the {x} after that?","Who held the same {y}?"),
 ("Whose {x} was it at first?","Who has that {x} now?","Who kept that {y}?"))
HIDDEN=(
 ("Who had the {x} before it moved?","Who had the {x} after it moved?","Who had the {y} both times?"),
 ("Who held the {x} before the transfer?","Who held the {x} after the transfer?","Who held the {y} the whole time?"),
 ("Who had the {x} at the start?","Who had the {x} at the end?","Who had the {y} from start to end?"),
 ("Who held the {x} at first?","Who held the {x} at the end?","Who kept the {y} the entire time?"),
 ("Who gave that {x} away?","Who got that {x} from someone?","Who kept hold of that {y}?"),
 ("Who gave the {x} to someone?","Who took the {x} from someone?","Whose {y} never moved?"),
 ("Who passed on that {x}?","Who was passed that {x}?","Who had that {y} from start to end?"),
 ("Who handed the {x} to someone?","Who was handed the {x}?","Who held on to that {y}?"))
ORIGINAL=(*base.EPISODES,*base.SINGLE)
BLIND=("near","later")
SALT=8550371


def stamp(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def phrase(q,m,lead):
    return " ".join((m,q) if lead else (q,m))


def lesson():
    rows=[]
    for j in range(192):
        x,y=Random(base.SALT+1237*j).sample(base.KEYS,2)
        for side in range(2):
            normal=[]
            other=[]
            for k in range(3):
                texts,task,target=base.event("course",j,side,k)
                normal.append(base.row(texts,task,target,j,side,k))
                pos=(j+3*k+(j//8))%8
                alt=ASK[pos][k].format(x=x,y=y)
                cmd=base.MODE[(j//4+k)%4][task-3]
                assert cmd in texts[-1] and (y if k==2 else x) in re.findall("[a-z]+",texts[-1])
                changed=phrase(alt,cmd,(j//16+k)%2)
                other.append(base.row([texts[0],changed],task,target,j,side,k))
            rows.extend(normal+other)
    return rows


def fresh(blocked):
    r=Random(SALT)
    out=[]
    while len(out)<144:
        v="".join(r.choice("bcdfghklmnprstwz" if i%2==0 else "aeiou")
                  for i in range(3+len(out)//3%3))
        if v not in blocked:
            blocked.add(v)
            out.append(v.capitalize())
    return out


def novel(names):
    rng=Random(SALT+7)
    out=[]
    for j in range(48):
        a,b,c=names[3*j:3*j+3]
        x,y=rng.sample(base.KEYS,2)
        model=j%8
        verb=(j//8+j)%2
        cmd=base.MODE[(j//2+j//8)%4][verb]
        for side in range(2):
            giver,receiver=(a,b) if not side else (b,a)
            change=base.EVENTS[(j+j//8)%4].format(a=giver,b=receiver,x=x)
            keep=base.OTHER[(j//3+j//8)%3].format(c=c,y=y)
            message=" ".join((keep,change) if (j//8)%2 else (change,keep))
            for k,v in enumerate((giver,receiver,c)):
                query=HIDDEN[model][k].format(x=x,y=y)
                line=phrase(query,cmd,j//16%2)
                out.append(base.row([message,line],3+verb,v.lower(),j,side,k))
    return out


def vocab(rows):
    return {s for v in rows for s in v["texts"]}


def freeze():
    course=lesson()
    original={tag:base.deck(tag) for tag in ORIGINAL}
    assert len(course)==2304
    old=base.deck("course")
    assert [v for i,v in enumerate(course) if i%6<3]==old[:1152]
    all_old=set.union(vocab(course),vocab(old),*(vocab(x) for x in original.values()))
    excluded={w.lower() for v in all_old for w in re.findall("[A-Za-z]+",v)}
    excluded.update(n.lower() for n in (*base.LEARN,*base.FRESH,*base.LONG,*base.PRINT))
    words=fresh(excluded.copy())
    assert len(set(words))==144 and not ({v.lower() for v in words}&excluded)
    post=novel(words)
    later=[dict(v,texts=[v["texts"][0],base.WAIT[v["pair"]%4],v["texts"][1]]) for v in post]
    assert not (vocab(post)&all_old)
    active=set(r["texts"][1] for i,r in enumerate(course) if i%6>=3)
    assert not active&set.union(*(vocab(r) for r in original.values()))
    assert len({v["texts"][0] for v in post})==96
    assert len({v["answer"] for v in post})==144
    for j in range(0,len(course),6):
        pair=course[j:j+6]
        assert len({u["texts"][0] for u in pair})==1
        assert all(a["answer"]==b["answer"] and a["task"]==b["task"] and
               a["texts"][1]!=b["texts"][1] for a,b in zip(pair[:3],pair[3:]))
    for j in range(0,len(post),6):
        group=post[j:j+6]
        assert len({u["task"] for u in group})==1
        assert group[0]["answer"]==group[4]["answer"] and group[1]["answer"]==group[3]["answer"]
        assert group[2]["answer"]==group[5]["answer"]
        assert all(a["texts"][1:]==b["texts"][1:] for a,b in zip(group[:3],group[3:]))
    for step in (course,post,later):
        for text in vocab(step):
            assert text.isascii() and text.isprintable() and len(text)<=72
            assert 0<len(re.findall("[A-Za-z]+",text))<=18
    assert sum(a["task"]==3 for a in post)==144
    data=dict(**original,near=post,later=later)
    seal=dict(practice=stamp(course),additional=stamp(ASK),new=stamp(HIDDEN),names=stamp(words),
            fresh=len(words),opening=len(vocab(course)),extra=len(active),seed=SALT,
            **{k:stamp(v) for k,v in data.items()})
    return course,data,seal


if __name__=="__main__":
    x,y,z=freeze()
    print(stamp(z),len(x),sum(map(len,y.values())),z["extra"])
