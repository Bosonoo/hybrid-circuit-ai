"""Examiner-only integrity check. Parse visible text independently of construction."""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestpass_cases import SETS,ALL,practice,STEPS,v,case


def recover(history,question):
    claims=history[0].split(". ")[:4]
    person={}
    place={}
    for claim in claims:
        direct=re.fullmatch(r"(\w+) (?:is carrying|has|carries|took|is holding|holds) the (\w+)",claim)
        inverse=re.fullmatch(r"The (\w+) (?:is with|belongs to) (\w+)",claim)
        location=re.fullmatch(r"(\w+) (?:went to|is at|stays in|moved to|arrived at|waits at) the (\w+)",claim)
        if direct:person[direct[2]]=direct[1]
        elif inverse:person[inverse[1]]=inverse[2]
        else:
            assert location,claim
            place[location[1]]=location[2]
    assert len(person)==len(place)==2 and set(place)==set(person.values())
    names={q:(q,owner,place[owner])for q,owner in person.items()}
    for event in history[1:]:
        for clause in event.split(". ")[:2]:
            match=re.fullmatch(r"(?:Today |Here |Let |Use |In our game |When I say |By |For now )(\w+) (?:means |stand for |for |is another name for |I mean |stands for )(?:a|the) (\w+)",clause)
            assert match and match[1]not in names and match[2]in names,clause
            names[match[1]]=names[match[2]]
    subject=re.search(r"(?:the|my) (\w+)(?: with them| now| go)?\?$",question)
    assert subject,question
    return names.get(subject[1])


def audit():
    n=0
    for seed in (1,2,3):
        for step in range(1,1+STEPS):
            for history,expected in practice(seed,step):
                missing=recover(history[:2],history[2])is None
                assert expected==[0,0,missing,missing,missing,0]
                n+=1
    k=0
    for dataset in SETS:
        for panel in ALL:
            for j in range(48):
                row=case(dataset,panel,j)
                prompt=row["lines"]
                t=row["first"]
                answer=recover(prompt[:t],prompt[t])
                assert row["absent"]==int(answer is None)
                if answer is not None:assert answer==tuple(v.case(dataset,panel,j)["roles"][0])
                assert recover(prompt[:t],prompt[-2])is not None
                k+=1
    print("Independently validated",n,"lesson and",k,"exam histories")


if __name__=="__main__":audit()
