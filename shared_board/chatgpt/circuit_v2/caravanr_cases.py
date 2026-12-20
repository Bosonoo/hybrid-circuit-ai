"""A curriculum-only change. Preserve every training choice and the prior test splits."""
from pathlib import Path
import sys
import random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caravan_cases as old
from caravan_cases import TRAVEL,PLACES,ACT,BLOCK,sign,exams,fill

SALT=7090011
NAMES=("a {s}","one {s}","the {s}","this {s}","my {s}","that {s}","our {s}",
       "a little {s}","a young {s}","a small {s}","the trip of {s}","a trip for {s}")
HEADERS=(" at "," near "," from "," passing "," beside "," visiting ",": ",". Go ",". Try ",
         ". Visit ",". See ",". From ",". Start at ",". First "," on a trip to ",". Trip: ",". Stops: ")
FINALS=(", {b}, {c}."," to {b}, then {c}."," to {b} to {c}.",", then {b} and {c}.",
        ", {b}, then {c}.",", next {b}, end {c}.",", then {b}, last {c}.",", {b} and {c}.",
        ", {b}, finally {c}.",", then {b}, then {c}."," via {b} to {c}.")
DESC=(" Last {c}, before it {b}, first {a}."," Last {c}, from {b}, start {a}.",
      " End at {c} via {b} from {a}."," Return order: {c} to {b} to {a}.",
      " Reverse stops: {c}, {b}, {a}."," Final {c}, middle {b}, begin {a}.",
      " End {c}, second {b}, first {a}."," Ends at {c}, via {b}, start {a}.",
      " In reverse, {c}, {b} and {a}."," Reverse the list: {c}, {b}, {a}.")
NEW=(
 "{v} our {s}. Take it from {a} past {b} to {c}.",
 "{v} a {s} by {a}, then by {b}, then by {c}.",
 "{v} my {s}. First up {a}, next {b}, then {c}.",
 "{v} the {s}. It visits {a}, {b}, {c} in turn.",
 "{v} a {s}: by {a}, go to {b}, stop at {c}.",
 "{v} my {s}. Give it stops: {a}, {b}, {c}.",
 "{v} one {s} near {a}, near {b}, then at {c}.",
 "{v} that {s} going via {a} and {b} to {c}.")
LATE=(
 "{v} my {s} ending at {c}, after {b}, from {a}.",
 "{v} a {s}. Last {c}. Prior {b}. First {a}.",
 "{v} a {s}. Read backwards: {c}, {b}, {a}.",
 "{v} this {s}. End is {c}, via {b}, from {a}.",
 "{v} the {s}. In reverse it saw {c}, {b}, {a}.",
 "{v} a {s}. Third {c}, second {b}, first {a}.",
 "{v} one {s}. Reverse the trip: {c}, {b}, {a}.",
 "{v} my {s}. Finish {c}, middle {b}, start {a}.")


def examples(view):
    if view in old.PANEL:
        yield from old.examples(view)
        return
    assert view in ("blind","late")
    forms=NEW if view=="blind" else LATE
    for k in old.examples("fresh"):
        j=k["index"]//2
        v=(ACT if k["intent"] else BLOCK)[(j+j//4)%4]
        yield dict(k,view=view,prompt=fill(forms[j%8],k["traveller"],k["order"],v))


def backwards(seed):
    r=random.Random(SALT+seed)
    pools=[[] for _ in range(24)]
    for x in range(1536):
        pools[x%24].append(x)
    # Six travellers across all four blocks. Balance the two orders
    # independently in examples with and without permission.
    return {x for q in pools for x in r.sample(q,len(q)//4)}


def training(i):
    r=random.Random(SALT+i+12345)
    reverse=backwards(i)
    reserved=set(old.FRESH+old.BACK+NEW+LATE)
    for z in old.training(i):
        v=next(v for v in (ACT if z["intent"] else BLOCK) if z["prompt"].startswith(v+" "))
        while True:
            start="{v} "+r.choice(NAMES)
            main="."+r.choice(DESC) if z["index"] in reverse else r.choice(HEADERS)+"{a}"+r.choice(FINALS)
            for letter in ("a","b","c"):
                if r.random()<.29:
                    main=main.replace("{"+letter+"}","the {"+letter+"}")
            form=start+main
            if form in reserved:
                continue
            p=form.format(v=v,s=TRAVEL[z["traveller"]],**dict(zip("abc",[PLACES[j] for j in z["order"]])))
            if len(p)<=72:
                break
        yield dict(z,prompt=p)


def audit():
    before=old.audit()
    held={v:list(examples(v)) for v in (*old.PANEL,"blind","late")}
    assert len({x["prompt"] for rows in held.values() for x in rows})==480
    for cases in held.values():
        for j in range(0,96,4):
            a,b,c,d=cases[j:j+4]
            assert a["layout"]==b["layout"]==c["layout"]==d["layout"]
            assert a["traveller"]==c["traveller"] and a["order"]==c["order"][::-1]
            assert sorted(a["prompt"])==sorted(c["prompt"])
    tests={x["order"] for x in held["blind"]}
    result=[]
    for i in (1,2,3):
        oldset=list(old.training(i))
        new=list(training(i))
        assert all(dict(a,prompt=b["prompt"])==b and b["order"] not in tests
                   for a,b in zip(oldset,new,strict=True))
        assert len(backwards(i))==384
        assert sum(not new[j]["intent"] for j in backwards(i))==96
        result.append(dict(seed=i,sha=sign(new),n=len(new),unique=len({x["prompt"] for x in new}),
                       words=sum(len(x["prompt"].split()) for x in new)))
    return dict(prior=sign(before),study=sign(held),rows=result)


if __name__=="__main__":
    data=audit()
    print(sign(data),data)
