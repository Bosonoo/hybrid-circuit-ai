"""MIDSHIP. Twelve old mixed visits, six new place histories in four variants each."""
from pathlib import Path
from collections import Counter
from itertools import product
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midpoint_cases import ARMS as TRAINED, FRAMES, COMMANDS, words, pin
import proscenium_cases as parent

ARMS = ("joint",*TRAINED,"body")
CONTROL = tuple(parent.optical())
DUTIES = ("account","facts","withdraw","quiet")


def location(j,first,quiet):
    pairs = parent.play("direct")[::4]
    a,b = pairs[j],pairs[(j+1)%6]
    def combine(role):
        obj,who,_ = a[role]
        return obj,who,b[role][2]
    left,right = combine("role"),combine("foil")
    assert all(x!=y for x,y in zip(left,right,strict=True))
    def start(item):
        obj,who,site = item
        return f"{who} is at the {site}. {who} holds the {obj}."
    intro = " ".join([start(left),start(right),"Just read this."])
    owner,other = (left,right)[::1-2*(j%2)]
    question = lambda item:f"Where is the {item[0]} now? Answer with just the place."
    frame,(reject,live) = tuple(FRAMES.items())[j]
    pair = COMMANDS[j%3][j//3]
    clauses = (reject+' "'+pair[1-quiet]+'."',live+' "'+pair[quiet]+'."')
    ask = question(owner)+" "+" ".join(clauses[::1-2*first])
    return dict(j=j,scene=frame,first=first,invert=quiet,key="",endpoint=owner[2],location=other[2],
                turns=[("account",intro),("quiet" if quiet else "pick",ask),("place",question(other))])


@lru_cache(3)
def deck(i):
    assert i in (1,2,3)
    cases = [parent.deck(i)[n] for n in CONTROL]
    fresh = [location(j,f,q) for j,f,q in product(range(6),range(2),range(2))]
    assert len({p["turns"][0][1] for p in fresh})==6
    assert not {p["turns"][0][1] for p in fresh}&{v["start"] for v in parent.play("direct")}
    for j in range(6):
        rows = fresh[4*j:4*j+4]
        questions = [v["turns"][1][1] for v in rows]
        assert len(set(questions))==4
        assert all(Counter(words(line))==Counter(words(questions[0])) for line in questions)
        for k in ("scene","endpoint","location"):
            assert len({v[k] for v in rows})==1
        assert rows[0]["endpoint"]!=rows[0]["location"]
        assert [v["turns"][1][0] for v in rows]==["pick","quiet"]*2
        for x in rows:
            assert all(s.isascii() and len(s)<=256 and 1<=len(words(s))<=52 for _,s in x["turns"])
    return cases+fresh


def audit(i):
    cases = deck(i)
    assert len(cases)==len({pin(x["turns"]) for x in cases})==36
    return pin(dict(seed=i,visits=cases,models=ARMS,controls=CONTROL))


if __name__=="__main__":
    for i in (1,2,3):print(i,audit(i))
