"""STOWAGE. Use only changed or unchanged fact turns as inputs. Goals are fixed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waystation_cases as c
from waystation_cases import pin,TESTS,PAIRS
ARMS=("advance","blank","source","target","register","scramble")
PANELS=("repeat","opposite","return")
DECK="91f8e37ef08ec38416de927da43ea4118104f194f29b2e3d3324f7d409af4712"


def notify(style):
    pairs=c.block(style,6,24)
    old=[];new=[]
    for n,(facts,menu,goals)in enumerate(pairs):
        twin=pairs[n^1][0]
        networks=set(sum(c.paths(facts,menu),[]))
        differ=[j for j,z in enumerate(facts)if twin[j]!=z]
        extra=[j for j,(a,b)in enumerate(facts)if a not in networks and b not in networks and b not in goals]
        assert len(differ)==2 and len(extra)>=2
        chosen=sorted(differ+extra[:2])
        for v,target in ((facts,old),(twin,new)):
            turn=[v[j]for j in chosen]
            assert all(u in v for u in turn)
            updated=dict(facts)
            updated.update(turn)
            assert updated==dict(v)
            target.append((turn,None))
    assert all(new[j]==old[j^1]for j in range(len(old)))
    return old,new


def seal():
    assert c.seal()==DECK
    return pin([DECK,[(v,notify(v))for v in ("plain","shift")]])


if __name__=="__main__":print(seal())
