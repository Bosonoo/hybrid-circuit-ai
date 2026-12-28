"""PROSCENIUM. Alternate the two orders independently with fixed accounts."""
from pathlib import Path
from functools import lru_cache
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_cases as prior
from pilothouse_cases import pin
from tacet_cases import play
from bandstand_cases import cases

COURSES=("opening","returning")
ARMS=("parent","joint")
SCENES=("direct","cancel","near","far")
KEYS=("account","facts","route","withdraw","story","place")
NO=("account","facts","withdraw")


@lru_cache(maxsize=3)
def deck(i):
    records=[]
    ordinary=prior.oldvisits(i)
    for j,(x,v,w)in enumerate(zip(prior.routes(),ordinary,play("direct"),strict=True)):
        intro=v["context"][0]
        ask,later=v["probes"]["direct"]
        stop,again=v["probes"]["cancel"]
        assert intro==w["start"]and ask==w["ask"]and later==again==w["later"]and stop.startswith(ask)
        other=w["foil"][2]
        chain=x["context"][:-2]
        assert len(chain)==x["depth"]//2
        steps=[]
        first=int(j%2==0)
        invert=int((j//2)%2==1)
        for scene in SCENES:
            turns=[("account",intro)]
            address=""
            key=""
            if scene in ("direct","cancel"):
                turns.append(("story"if scene=="direct"else"withdraw",ask if scene=="direct"else stop))
            else:
                key=scene+("2"if invert else"")
                address=x["correct"][prior.TASKS.index(key)]
                hop=("route",x["probes"][key][0])
                turns=[("facts",q)for q in chain]+turns
                if first:turns.append(hop)
                turns.extend([("withdraw",stop),("story",ask)])
                if not first:turns.append(hop)
            turns.append(("place",later))
            assert all(k in KEYS and 1<=len(q)<=256 and q.isascii()and
                 1<=len(re.findall("[A-Za-z]+",q))<=52 for k,q in turns)
            steps.append(dict(j=j,scene=scene,key=key,first=first,invert=invert,
                depth=x["depth"],panel=x["panel"],turns=turns,location=other,endpoint=address))
        a,b=steps[-2:]
        assert a["endpoint"]!=b["endpoint"]
        assert all(k==n and (s!=u)==(k=="route")for (k,s),(n,u)in zip(a["turns"],b["turns"],strict=True))
        records.extend(steps)
    assert len(records)==96
    assert len({pin(t["turns"])for t in records if t["key"]})==48
    return records


def task(i,n):
    # No answers, scenario type, task names, turn roles, route choice or scorer index.
    item=deck(i)[n]
    j=item["j"]
    turns=[]
    for k,(_,q)in enumerate(item["turns"]):
        theme=(j+k)%2
        env=dict(scene=2909609+137*j+211*k,face=theme,delay=16*theme,drop=False,
                 scatter=True,phrase="",cancel=False)
        turns.append(("account",q,env))
    return dict(kind="ordinary",turns=turns)


def optical():
    return [4*j+b for j in range(6)for b in (2,3)]


def audit(i):
    whole=deck(i)
    for n,r in enumerate(whole):
        assert SCENES[n%4]==r["scene"]and n//4==r["j"]
        if n%4<2:
            line=cases(i,"page"+r["scene"]+str(r["j"]//12))[r["j"]%12]
            assert [v[1]for v in line["turns"]]==[q for k,q in r["turns"]]
        elif n%4==2:
            assert [s for k,v,s in task(i,n)["turns"]]==[s for k,v,s in task(i,n+1)["turns"]]
    counts={}
    for item in whole:
        if item["key"]:
            key=item["first"],item["invert"],item["scene"]
            counts[key]=counts.get(key,0)+1
    assert len(counts)==8 and set(counts.values())=={6}
    return pin((whole,[task(i,n)for n in optical()]))


if __name__=="__main__":
    for i in (1,2,3):
        print("PROSCENIUM",i,audit(i),len({pin(r["turns"])for r in deck(i)}),
              len({pin(r["turns"][:r["depth"]//2+1])for r in deck(i)if r["key"]}),
              sum(r["endpoint"]==r["location"]for r in deck(i)))
