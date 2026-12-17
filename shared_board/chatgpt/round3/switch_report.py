"""R3SWITCH. Grade choices, trajectories and paired interventions offline."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch_exam import (CODE,ARMS,TAGS,OUT,STYLES,SETTINGS,PROBES,N,SALT,check,load,
                          product,CLAMPS)
from switch_practice import audit
from overlap_report import decode,verdict,bootstrap,DRAWS
from canvas_report import write


@lru_cache(maxsize=4)
def blocks(salt,d):
    rng=np.random.default_rng([740523,salt,d])
    return rng.multinomial(N,np.full(N,1/N),size=DRAWS).astype(float)


def order(doc,i,tag,arm,words,wrong):
    v=doc["orders"][i]
    if arm=="old":
        assert v["identical"]
        return
    forms=SETTINGS[i]
    rows=[(key,j,fmt) for key,group in forms.items() for j,fmt in enumerate(group)]
    assert len(v["actions"])==len(rows)==40
    if arm=="word":
        assert v["identical"]
    if i:
        assert doc["orders"][0]["opposites"]==v["opposites"]
    right=0
    for (k,j,q),act in zip(rows,v["actions"],strict=True):
        assert 0<=act<=7
        if act!=CLAMPS[k]:
            wrong.append(dict(model=tag[0],seed=tag[-1],arm=arm,style=STYLES[i],
                         role=k,form=j,question=q,expected=CLAMPS[k],seen=act))
        elif k!="show":
            right+=1
    a,b=v["opposites"]
    words.append(dict(model=tag[0],seed=tag[-1],arm=arm,style=STYLES[i],
               regular=right,camera=sum(x==0 for x in v["actions"][:2]),
               identical=int(v["identical"]),largest_difference=v["difference"],
               accept=a,reject=b,correct_pair=int((a,b)==(3,7))))


def report():
    check()
    root=OUT/CODE
    keys=set(product(SALT,(1,4),PROBES,(True,False),range(len(STYLES))))
    marks={}
    rows=[]
    intervals=[]
    contrasts=[]
    lex=[]
    wrong=[]
    for tag in TAGS:
        f=tag[0]
        seed=int(tag[-1])
        train=load(root/(tag+"_fit.json"))
        assert train["tag"]==tag
        records={}
        for arm in ARMS:
            doc=load(root/(tag+"_"+arm+"_test.json"))
            sig=train["original"] if arm=="old" else train["fits"][arm]["model"]
            assert doc["tag"]==tag and doc["arm"]==arm
            assert doc["model"]==sig and doc["body"]==train["body"]
            assert len(doc["orders"])==len(STYLES)
            for i in range(len(STYLES)):
                order(doc,i,tag,arm,lex,wrong)
            seen=set()
            for page in doc["panels"]:
                s,d,g,e,i=case=tuple(page[k] for k in ("salt","depth","gap","early","fresh"))
                assert case in keys and case not in seen
                seen.add(case)
                assert marks.setdefault(case,page["proof"])==page["proof"]
                assert 0<=page["drift"]<.0001
                values=decode(page["bits"])
                records[arm,case]=values
                stats,bounds=bootstrap(values,blocks(s,d))
                fail=verdict(d,e,stats)
                meta=dict(model=f+arm,arm=arm,seed=seed,style=STYLES[i],salt=s,depth=d,
                          gap=g,early=int(e))
                rows.append(dict(**meta,**stats,passed=int(not fail),failed="|".join(fail)))
                for name in ("pair_point","pair_all","pair_name","pair_draw","ambiguity","replace",
                             "erase_loss","donor","length_gain"):
                    intervals.append(dict(**meta,quantity=name,mean=stats[name],
                                   lower=bounds[name][0],upper=bounds[name][1]))
            assert seen==keys
        for a,b in (("all","old"),("all","one"),("all","word"),("all","l100"),
                    ("l100","l10"),("l100","l1"),("l1","one")):
            for case in sorted(keys):
                s,d,g,e,i=case
                x,y=records[a,case],records[b,case]
                delta={name:x[name]-y[name] for name in ("pair_point","pair_all")}
                outcome,confidence=bootstrap(delta,blocks(s,d))
                for k,val in outcome.items():
                    contrasts.append(dict(model=f,seed=seed,style=STYLES[i],salt=s,depth=d,
                                 gap=g,early=int(e),first=a,second=b,quantity=k,
                                 gain=val,lower=confidence[k][0],upper=confidence[k][1]))
        print(tag,"panels checked",len(records),flush=True)
    assert len(set(marks.values()))==len(keys)
    write(root/"per_panel.csv",rows)
    write(root/"commands.csv",lex)
    write(root/"errors.csv",wrong)
    write(root/"intervals.csv",intervals)
    write(root/"differences.csv",contrasts)


if __name__=="__main__":
    audit()
    report()
