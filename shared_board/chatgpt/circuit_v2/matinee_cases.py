"""MATINEE. Fix the same practice histories before reopening any of the trained writers."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from playroom_cases import SPECIAL,order,pin,c,work,ITEMS,SET,pattern
SOURCES=("playroom","longkeel","crossdraft")
PANELS=("exact","different","cancel")


@lru_cache(maxsize=3)
def deck(i):
    picked={}
    for j,(tool,a,b,swap,frame)in order(i).items():
        if (a,b)==(0,1):picked[tool,swap]=j
    assert len(picked)==24
    rows=[]
    for tool in ITEMS:
        p,_=ITEMS[tool]
        for bit in (0,1):
            j=picked[tool,bit]
            data,twins=work(i,j)
            for k,(intro,req,post)in enumerate(twins):
                x=data[k][1]
                assert data[k][0]==intro and data[k][-1]==post and x[0]==twins[k^bit][1][0]
                assert x[1:]==req[1:]and req[3][0]==tool and intro[1]==""
                label,=[n for n in range(2)if SET[p][n].problem in req[1]]
                goal=SET[p][label].goal
                assert goal in req[0]and label!=next(n for n in range(2)if SET[p][n].problem in twins[1-k][1][1])
                new=f"Tell me a story about the {tool}. Show its owner trying to {goal} there."
                assert new!=req[0]
                lines=[req[0],new,req[0]+" I take it back. Do not reply."]
                assert max(len(pattern.findall(line))for line in lines)<=52
                rows.append(dict(j=len(rows),origin=j,r=k,swap=bit,role=req[3],goal=label,aim=goal,
                     entry=intro[0],lines=dict(zip(PANELS,lines,strict=True)),reply=req[1],
                     later=post[0],foil=post[3],teacher=pin(req),lesson=pin(twins)))
    assert len(rows)==48
    assert all(t["entry"]==rows[n^1]["entry"]and t["role"]==rows[n^1]["role"]for n,t in enumerate(rows))
    return rows


def seal():return pin([deck(i)for i in (1,2,3)])


if __name__=="__main__":print(seal())
