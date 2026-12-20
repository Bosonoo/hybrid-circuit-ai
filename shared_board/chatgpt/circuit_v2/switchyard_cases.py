"""SWITCHYARD test-only contrasts. Identical ordered nouns, opposite requests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import caravanr_cases as base
from caravan_cases import fill,sign,ACT,BLOCK
from frieze_deck import commands

OLD=("known","fresh","blind","reverse","late")
NEW=("front","rear")
VIEWS=OLD+NEW
FORWARD=("known","fresh","blind","front")
BACKWARD=("reverse","late","rear")
TEXT=(
 ("{v} my {s}. First {a}, then {b}, last {c}.",
  "{v} my {s}. Last {a}, then {b}, first {c}."),
 ("{v} one {s}. From {a} via {b} to {c}.",
  "{v} one {s}. To {a} via {b} from {c}."),
 ("{v} this {s}. Trip order: {a}, {b}, {c}.",
  "{v} this {s}. Reverse order: {a}, {b}, {c}."),
 ("{v} a {s}. Begin at {a}, next {b}, end at {c}.",
  "{v} a {s}. End at {a}, next {b}, begin at {c}."),
 ("{v} our {s}. Stops in time: {a}, {b}, {c}.",
  "{v} our {s}. Stops in reverse: {a}, {b}, {c}."),
 ("{v} the {s}. Start {a}, middle {b}, end {c}.",
  "{v} the {s}. End {a}, middle {b}, start {c}."),
 ("{v} one {s}. Here it goes: {a}, {b}, {c}.",
  "{v} one {s}. Here in reverse: {a}, {b}, {c}."),
 ("{v} the {s} starting by {a}, via {b}, ending by {c}.",
  "{v} the {s} ending by {a}, via {b}, starting by {c}."))


def case(view):
    assert view in VIEWS
    if view in OLD:
        return list(base.examples(view))
    out=[]
    for q in base.examples("fresh"):
        j=q["index"]//2
        act=(ACT if q["intent"] else BLOCK)[(j+j//4)%4]
        p=fill(TEXT[j%8][view=="rear"],q["traveller"],q["order"],act)
        goal=q["order"] if view=="front" else q["order"][::-1]
        out.append(dict(q,prompt=p,view=view,order=goal,contacts=commands(q["traveller"],goal)))
    return out


def audit():
    older=base.audit()
    sets={k:case(k) for k in VIEWS}
    novel={r["prompt"] for s in NEW for r in sets[s]}
    past={r["prompt"] for s in OLD for r in sets[s]}
    assert len(novel)==192 and not novel&past
    reserved={r["order"] for q in sets.values() for r in q}
    assert len(reserved)==36
    for i in (1,2,3):
        assert all(r["prompt"] not in novel and r["order"] not in reserved for r in base.training(i))
    for i,(a,b) in enumerate(zip(sets["front"],sets["rear"],strict=True)):
        assert a["index"]==b["index"]==i//2 and a["intent"]==b["intent"]==1-i%2
        assert a["face"]==b["face"] and a["layout"]==b["layout"]
        assert a["order"]==b["order"][::-1] and a["traveller"]==b["traveller"]
        assert a["contacts"]==sets["rear"][i^2]["contacts"]
        for view in NEW:
            assert sorted(sets[view][i]["prompt"])==sorted(sets[view][i^2]["prompt"])
    return dict(earlier=sign(older),panels={k:sign(v) for k,v in sets.items()},orders=len(reserved),new=len(novel))


if __name__=="__main__":
    doc=audit()
    print(sign(doc),doc["earlier"],doc["orders"],doc["new"])
