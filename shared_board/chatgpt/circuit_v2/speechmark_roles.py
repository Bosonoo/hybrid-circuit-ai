"""SPEECHMARK. Retrospective split of inactive quotes by the actual request."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from speechmark_counts import (rows,pin,buckets,rates,ARMS,VARY,design,BLOCKS,cards)


def recount():
    lines=list(rows("commands","speechmark"))
    by=buckets(lines,"seed","arm")
    totals={(r["seed"],r["arm"],r["variant"]):r for r in rows("summary","speechmark")}
    for receipt in rows("runs","speechmark"):
        i=receipt["seed"]
        assert receipt["commands"]==pin([r for r in lines if r["seed"]==i])
        for a in ARMS:
            obs=rates(by[i,a])
            for version in VARY:
                groups=Counter()
                for j in range(len(BLOCKS)):
                    f,sep,kind=BLOCKS[j]
                    for (pos,n),_,_,p,b in design(j):
                        x=obs[j,cards(j)[version,pos,n]][0]
                        if not p:
                            # In conflict trials the quoted rival wants the opposite action.
                            assert (kind=="conflict")==((n%2==0)==(b<0))
                            groups[b,n%2,x]+=1
                total=totals[i,a,version]
                for b,k in ((-1,"inactive"),(1,"other_go")):
                    assert sum(count for (s,t,x),count in groups.items()if s==b and t!=x)==total[k]
                    for target in (0,1):
                        z=[groups[b,target,x]for x in range(4)]
                        assert sum(z)==160
                        yield dict(seed=i,arm=a,variant=version,inactive=b,quiet=target,n=160,
                                   speak=z[0],wait=z[1],other=sum(z[2:]),errors=160-z[target])


if __name__=="__main__":
    result=list(recount())
    if sys.argv[1:]==["collect"]:
        from report import output
        output("speechmark_roles_001.csv",result)
    else:assert not sys.argv[1:]
    assert result==list(rows("roles","speechmark"))
    for r in result:
        if r["arm"]=="linked"and r["inactive"]==-1 and not r["quiet"]:
            print("SPEECHMARK rival",*r.values())
