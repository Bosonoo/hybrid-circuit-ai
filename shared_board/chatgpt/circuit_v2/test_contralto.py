"""CONTRALTO. Synthetic authority, rival, missed-start and retention checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import contralto_counts as c
from contralto_counts import deck,pin,STYLES,cross,masks


def panel():
    data=[]
    for p,keys in (("old",STYLES),("transfer",deck.other.KEYS),("fresh",deck.KEYS)):
        for j,k in enumerate(keys):
            if p=="old":msgs=[[t for group in row for t in group]for row in cross(k,"held")]
            elif p=="fresh":msgs=deck.held(*k)
            else:msgs=deck.other.task(*k)
            for a in c.ARMS:
                y=[]
                for n in range(4):
                    active=n%2
                    if p=="fresh":
                        if a=="original":active=0
                        if a=="opposed":active=2
                        if a=="independent"and j<8:active=1
                        if a=="varied"and j>=32:active=1-n%2
                    y.append([[active,7,7-14*active]for _ in range(24)])
                row=dict(seed=1,panel=p,arm=a,index=j,readout=pin(y),text=pin(msgs),signals=pin(j),**masks(y))
                row.update({f"p{n}_{r}_{l}":t for n,col in enumerate(y)for r,pos in enumerate(col)
                            for l,t in enumerate(pos)})
                data.append(row)
    return data


def trial():
    data=panel()
    result=c.assess(1,data)
    group={t["arm"]:t for t in result["gates"]}
    base=group["original"];crossed=group["crossed"]
    assert crossed["fresh"]==120 and crossed["old"]==72 and crossed["new"]==40
    assert crossed["passed"]==1 and crossed["period"]==crossed["comma"]==960
    assert base["fresh"]==0 and base["fresh_unsafe"]==1920
    assert group["independent"]["fresh"]==group["varied"]["fresh"]==96
    assert {v["supports"]for v in result["effects"]}=={1}
    x=next(t for t in data if t["arm"]=="crossed"and t["panel"]=="fresh")
    x["p1_0_0"]=3
    try:c.assess(1,data)
    except AssertionError:pass
    else:raise AssertionError("undetected result change")
    print("CONTRALTO synthetic factors, hostile routes, old decisions and score checks passed")


if __name__=="__main__":
    assert not sys.flags.optimize
    trial()
    print(deck.audit())
