"""Reconstruct answers from the actual printed questions, independently of the generator."""
from collections import Counter
import re


def count(text):
    parts=text.split(". ")
    who,n,thing=re.fullmatch(r"At the stall (\w+) started with (\d+) (\w+)",parts[0]).groups()
    bag=[thing]*int(n)
    distractions=0
    for s in parts[1:-1]:
        if re.fullmatch(r"A neighbour separately counted \d+ coins",s):
            distractions+=1
            continue
        a,verb,k,obj=re.fullmatch(r"(\w+) (gave away|obtained) (\d+) (\w+)",s).groups()
        assert who==a and obj==thing
        for _ in range(int(k)):
            if verb=="gave away":
                bag.pop()
            else:
                bag.append(obj)
    assert distractions==1 and parts[-1]==f"How many {thing} did {who} end up with? Just the number."
    return str(len(bag)),len(parts)-3


def order(text):
    facts=text.split(". ")
    precedes=set()
    for s in facts[:-1]:
        a,d,b=re.fullmatch(r"(\w+) checked in (later|earlier) than (\w+)",s).groups()
        precedes.add((b,a) if d=="later" else (a,b))
    people=set(t for row in precedes for t in row)
    while True:
        more={(x,z) for x,y in precedes for v,z in precedes if y==v}-precedes
        if not more:
            break
        precedes.update(more)
    assert len(precedes)==len(people)*(len(people)-1)//2 and all(a!=b for a,b in precedes)
    by_place={sum(b==v for _,b in precedes):v for v in people}
    assert sorted(by_place)==list(range(len(people)))
    rank=re.fullmatch(r"Who was (\w+) to check in\? Just a name\.",facts[-1])[1]
    pos=dict(first=0,second=1,third=2,fourth=3,fifth=4)[rank]
    assert len(people)==3 or 0<pos<len(people)-1
    return by_place[pos],len(people)


def verify(rows):
    assert Counter(t for t,*_ in rows)==dict.fromkeys(
        "person0 thing0 person1 thing1 owned ask sum1 sum3 rank3 rank6".split(),32)
    assert len({q for _,_,q,_,_ in rows})==320
    groups={}
    for task,j,text,ref,alt in rows:
        if task.startswith("rank"):
            assert order(text)==(ref,int(task[-1]))
        elif task.startswith("sum"):
            assert count(text)==(ref,int(task[-1]))
        else:
            groups.setdefault(j,{})[task]=(text,ref,alt)
    for group in groups.values():
        a,b=group["person0"][1:]
        assert a!=b and group["person1"][1:]==group["thing0"][1:]==group["ask"][1:]==(b,a)
        assert group["thing1"][1:]==(a,b)
        for label,(text,gold,foil) in group.items():
            if label=="owned":
                assert " a "+gold+"." in text and f"belongs to {a}?" in text
                continue
            assert gold in text and foil in text
            assert (text.index(gold)<text.index(foil))==label.startswith("person")
