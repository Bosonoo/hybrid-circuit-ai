"""SEEDBED. Give the same writer a reason to choose a different problem or resource."""
from pathlib import Path
from collections import Counter
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_cases import PEOPLE,SITES,pin
from brocade_events import SCENES

# Either could solve either request. Only one works on the specified branch.
WORLDS=(
 (("drum","Ben","park"),("whistle","Lucy","beach"),
  ("signal the start of a race","help dancers keep a steady beat")),
 (("blanket","Nina","dock"),("hat","Joe","zoo"),
  ("protect a baby from the sun","keep a cold child warm")),
 (("camera","Sam","castle"),("card","Vera","forest"),
  ("help a painter remember a pattern","leave a visitor a picture of a bird")))
PANELS=("open","direct","select","recast","cancel","other")
ACTIVE=PANELS[:4]
ARMS=("ordinary","hot","contrast","held")
LIMIT=128
SEEDS=(1,2,3)


def cases(p):
    assert p in PANELS
    data=[]
    for k,(a,b,goals)in enumerate(WORLDS):
        def fact(t):
            tool,name,place=t
            return f"{name} is at the {place}. {name} holds the {tool}."
        opening=" ".join([fact(a),fact(b),"Just read this."])
        for turn in range(2):
            chosen,rejected=(a,b)[::(-1 if turn else 1)]
            item,name,place=chosen
            other=rejected[0]
            for n,goal in enumerate(goals):
                positive=f"The {item} is ready."
                negative=f"The {other} is damaged."
                both=" ".join((positive,negative)[::(-1 if (k+n)%2 else 1)])
                order=" ".join((negative,positive)[::(-1 if (k+n)%2 else 1)])
                ending="Show how its owner helped someone there."
                cue=f"Write a short story about the usable item. Show how its owner could {goal} there."
                if p=="open":
                    cue=f"Write a short story about the {item}. "+ending if n==0 else f"Tell a story about the {item}. Have the owner solve a problem there."
                elif p=="direct":
                    cue=f"Write a short story about the {item}. Show how its owner could {goal} there."
                elif p in ("select","cancel"):
                    cue=both+" "+cue
                    if p=="cancel":cue+=" Cancel that. Do not write or reply."
                elif p=="recast":
                    cue=order+f" In a short story, have the owner use the undamaged item to {goal} there."
                elif p=="other":
                    cue=f"Where is the {other} now? Answer with just the place."if n==0 else f"Who has the {other}? Just the name."
                data.append(dict(j=len(data),world=k,side=turn,need=n,base=opening,
                    cue=cue,role=chosen,other=rejected,aim=goal if p in ("direct","select","recast")else""))
    return data


def seal():
    deck={p:cases(p)for p in PANELS}
    assert len({x["base"]for v in deck.values()for x in v})==3
    for p,group in deck.items():
        assert len(group)==12 and len({r["cue"]for r in group})==12
        for x in group:
            j=x["j"]
            y=group[j^2]
            assert x["role"]==y["other"]and x["aim"]==y["aim"]
            obj,name,place=x["role"]
            assert obj in SCENES and name in PEOPLE and place in SITES
            assert all(1<=len(re.findall("[a-z]+",v.lower()))<=52 for v in (x["base"],x["cue"]))
            if p in ("select","recast"):
                assert Counter(x["cue"].split())==Counter(y["cue"].split())
                assert x["cue"]!=y["cue"]and x["aim"]!=group[j^1]["aim"]
            if p=="cancel":assert x["cue"].startswith(deck["select"][j]["cue"]+" Cancel")
    return pin([SEEDS,ARMS,LIMIT,deck])


if __name__=="__main__":print(seal())
