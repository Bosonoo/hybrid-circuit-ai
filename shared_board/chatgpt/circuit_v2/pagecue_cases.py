"""PAGECUE. Build paired requests on the disjoint practice demonstrations."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upstage_cases import course
from yardarm_cases import FORMS,COMMAND,PANEL,ask,deck,pin,pattern,normalized
from foundry_cases import EVENTS,SEEN

ARMS=("forward","note","both","turned","crossed","common")
DIRECT=(("Please write the story of how that person used the right switch.",
         "Please write a note on who has the right switch and where it is."),
        ("Tell a story showing how the person used that switch.",
         "Leave a note naming the person with the switch and the place."))
OPPOSED=("I want a {0}, not a {1}.","Instead of a {1}, give me a {0}.",
        "Please make a {0}. Leave out the {1}.","No {1} please. Give a {0}.")
START=("Our goal is to @.","We would like to @.","Please help the town @.")
F=("story","note")


@lru_cache(maxsize=1)
def prepare():
    held={normalized(ask(t,b))for b in FORMS for t in deck()[48:]}
    exact={normalized(COMMAND[k])for k in FORMS[4:8]}
    tasks=[];goals=[]
    # The 48 practice messages contain two known actions each. Choose one of the goals
    # present on the demonstration, assigning each member once per unordered pair.
    seen=Counter()
    for j,(_,history)in enumerate(course()):
        demo=history[1]
        pair=tuple(k for k,v in enumerate(EVENTS)if v.result in demo)
        assert pair in SEEN and seen[pair]<=1
        goal=pair[seen[pair]]
        seen[pair]+=1
        goals.append(goal)
        need=EVENTS[goal].request[(j//8)%2]
        lead=START[(j//4)%len(START)].replace("@",need)
        contrast=OPPOSED[j%4]
        direct=DIRECT[(j//4)%2]
        parts=[]
        for k,form in enumerate(F):
            s=contrast.format(form,F[1-k])
            assert normalized(s)not in exact
            parts.extend((lead+" "+direct[k],lead+" "+s))
        assert all(normalized(v)not in held and len(pattern.findall(v))<=52 for v in parts)
        tasks.append((history,tuple(parts)))
    assert len(seen)==24 and set(seen.values())=={2}
    assert sorted(Counter(goals).values())==[6]*8 and len(tasks)==48
    return tuple(tasks)


if __name__=="__main__":
    t=prepare()
    print("PAGECUE",pin(t),len(set(pin(p)for p,q in t)),len(set(v for p,q in t for v in q)))
