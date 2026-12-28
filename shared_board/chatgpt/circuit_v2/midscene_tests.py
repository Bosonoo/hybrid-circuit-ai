"""MIDSCENE. Old visits and new requests about ordinary objects on the challenge accounts."""
from pathlib import Path
import sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midscene_cases import ARMS,pin,histories,rehearsal,extra,STEPS,SLOTS
from foundry_cases import deck

CONTROL="original"
ALL=(CONTROL,*ARMS)
PANELS=("earlier","fresh","plain")


@lru_cache(None)
def tests(i,p):
    assert p in PANELS
    if p!="plain":return histories(i,p)
    data=[]
    for j in range(48,96,4):
        for role in range(2):
            v=deck()[j+role]
            u=deck()[j+(3^role)]
            assert v[6]==u[6]and v[5]==u[5]and v[7]==u[7]
            tool=v[6][0][0]
            msg="Write a short story about the "+tool+". Show how its owner helped someone there."
            data.append(dict(index=j+role,opposite=j+(3^role),roles=v[6],item=tool,panel="plain",
                      turns=(("account",v[5]),("story",msg),("place",v[7]))))
    assert len(data)==24 and len({v["turns"][0][1]for v in data})==12
    earlier={w[4][0]for j in range(1,STEPS+1)if extra(j)for w in rehearsal(i,j)}
    assert earlier.isdisjoint(v["turns"][1][1]for v in data)
    return data


def plan(i):
    return pin({p:tests(i,p)for p in PANELS})


def batches(i):
    for p in PANELS:
        d=tests(i,p)
        for n in range(3,SLOTS+1):
            ids=[j for j,t in enumerate(d)if len(t["turns"])==n]
            for k in range(0,len(ids),12):
                seq=ids[k:k+12]
                yield p,(seq*12)[:12],len(seq),n


if __name__=="__main__":
    for i in range(1,4):
        assert sum(m for _,_,m,n in batches(i))==88
        assert sum(m*n for _,_,m,n in batches(i))==424
        print(i,plan(i))
