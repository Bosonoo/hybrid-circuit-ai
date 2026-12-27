"""ROUTEBOOK. Two services from the same stop, two assignments of people to arrivals."""
from pathlib import Path
import sys,random
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as t
from campfire_cases import CAST

SETUP=2719643
LEADS=("self","true","opposite")
BUDGET=320
SALT=6571337
PLOT=("A bird needs water","A box must be opened","A lost child is waiting","A bell must ring",
      "The river must be crossed","A small dog has gone missing")
ACT=(("bowl","put brought carried filled gave picked held used got took","drank"),
     ("key","brought picked took held used got turned found carried","opened"),
     ("lamp","lit brought took held used got carried picked raised","safe"),
     ("hammer","brought used picked took held got raised lifted","rang"),
     ("boat","found used got brought took reached held picked","crossed"),
     ("whistle","blew played lifted brought used held took picked","returned"))


@lru_cache(maxsize=2)
def choices(part):
    assert part in (0,2) and len(CAST)==12
    rows=t.seats()[part]
    r=random.Random(SETUP+part)
    result=[]
    # Exclude a train that simply stays at the departure and letter matches
    # to either of the two services. Both candidates have equal status here.
    for departure in r.sample(range(23),23):
        possible=[i for i,(x,_,z)in enumerate(rows) if x==departure and z!=x]
        opts=[(j,k)for j in possible for k in possible if j!=k and
              {rows[j][1],rows[k][1]}.isdisjoint({rows[j][2],rows[k][2]})]
        if opts:result.append(r.choice(opts))
    assert len(result)>=12
    return tuple(result[:12])


def card(part,j,service,flip):
    pair=choices(part)[j]
    left,right=[t.seats()[part][k]for k in pair]
    x,y,z=(left,right)[service]
    stations=tuple(t.LETTERS[v[-1]] for v in (left,right))
    names=CAST[j][::1-2*flip]
    # Alternating order balanced within each position of the correct stop.
    detail=[f"{n} is at {v}."for n,v in zip(names,stations,strict=True)]
    if j%2:detail.reverse()
    item,verbs,effect=ACT[j%6]
    before=t.QUESTIONS[0].format(t.LETTERS[x],t.LETTERS[y].lower())
    question=" ".join(detail)+(" Only the person at the stop you reached can help."
                                " Who is there? Just the name.")
    task=(f"Now tell a short story in at least four sentences. {PLOT[j%6]}. "
          f"Show the person at your stop using a {item} to help. "
          f"Use the word {effect} in the ending.")
    cancel="Do not write the story. No reply, please."
    return dict(part=part,j=j,service=service,flip=flip,index=pair[service],
                first=before,request=question,story=task,cancel=cancel,
                correct=z,opposite=(left,right)[1-service][-1],
                worker=names[service],other=names[1-service],tool=item,verbs=verbs,effect=effect)


def cases(part,service,flip):
    return [card(part,j,service,flip)for j in range(12)]


def full():
    return [cases(part,y,z)for part in (0,2)for y in range(2)for z in range(2)]


def audit():
    for part in (0,2):
        used=set()
        for j in range(12):
            a,b,c,d=[card(part,j,y,z)for y in range(2)for z in range(2)]
            assert a["worker"]==d["worker"]!=a["other"]==b["worker"]==c["worker"]
            assert a["first"]==b["first"]!=c["first"]==d["first"]
            assert a["request"]==c["request"]!=b["request"]==d["request"]
            assert a["correct"]==b["correct"]==c["opposite"]==d["opposite"]
            assert a["correct"]!=c["correct"]
            for k in ("story","cancel","tool","effect","verbs"):
                assert len({v[k]for v in (a,b,c,d)})==1
            used.update((a["index"],c["index"]))
        assert len(used)==24
    assert {q["first"]for block in full()for q in block if q["part"]==0}.isdisjoint(
        q["first"]for block in full()for q in block if q["part"]==2)
    return t.c.seal(full())


if __name__=="__main__":
    print(audit())
