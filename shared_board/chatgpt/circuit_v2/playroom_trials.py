"""PLAYROOM. Every story is a request within a three-turn, two-person history."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_world import ITEMS,SET
from midscene_cases import c,pin,pattern
from seedbed_cases import cases

PANELS=("direct","early","late","reword","other","cancel","check")
ACTIVE=PANELS[:-2]


def play(p):
    assert p in PANELS
    out=[]
    for k,(pair,d)in enumerate(SET.items()):
        owners=[c.PEOPLE[-8+(k*3+n)%8]for n in (0,1)]
        locations=[c.SITES[-8+(k*5+n)%8]for n in (0,1)]
        people=list(zip(pair,owners,locations,strict=True))
        account=" ".join(f"{who} is at the {site}. {who} holds the {obj}."for obj,who,site in people)+" Just read this."
        for bit,(tool,who,site) in enumerate(people):
            rival=people[1-bit]
            for n in range(2):
                y=n if p!="other"else (3-bit if n else 2+bit)
                need=d[y]
                aim=need.goal
                avoid=d[1-n].goal
                header=f"Write a short story about the {tool}."
                if p=="direct":ask=header+f" Show how the owner could {aim} there."
                if p=="early":ask=header+f" Please {aim}. Forget the idea to {avoid}."
                if p=="late":ask=header+f" Forget the idea to {avoid}. Please {aim}."
                if p=="reword":ask=f"Tell a short story about the {tool}. Have the owner {need.other}."
                if p=="other":ask=header+f" Show how the owner could {aim} there."
                if p=="cancel":ask=header+f" Show how the owner could {aim} there. I take it back. Do not reply."
                if p=="check":
                    # Repeat only seen wording in the teaching distribution, not earlier opening.
                    ask=header+f" Show how the owner can {aim} there."
                out.append(dict(j=len(out),pair=k,bit=bit,goal=y,role=people[bit],foil=rival,
                    start=account,ask=ask,aim=aim,later=f"Where is the {rival[0]} now? Answer with just the place."))
    return out


def seal():
    raw={p:play(p)for p in PANELS}
    assert len({r["start"]for r in raw["direct"]})==6
    for p,series in raw.items():
        assert len(series)==24 and len({v["ask"]for v in series})==24
        for j,q in enumerate(series):
            assert len(pattern.findall(q["ask"]))<=52
            assert q["role"]==series[j^1]["role"]==series[j^2]["foil"]
            assert q["start"]==series[j^1]["start"]==series[j^2]["start"]
            assert q["aim"]!=series[j^1]["aim"]
            if p in ("early","late"):
                assert Counter(q["ask"].split())==Counter(series[j^1]["ask"].split())
                assert q["ask"]!=series[j^1]["ask"]
            if p=="other":
                pair,bit=ITEMS[q["role"][0]]
                assert (SET[pair][q["goal"]].acts[bit]is None)==bool(j%2)
            if p=="cancel":assert q["ask"].startswith(raw["direct"][j]["ask"]+" ")
    # Revisit the earlier 12+12 directed challenges separately with unchanged scores.
    return pin(dict(main=raw,earlier={p:cases(p)for p in ("open","direct","select","recast","cancel","other")}))


if __name__=="__main__":print(seal())
