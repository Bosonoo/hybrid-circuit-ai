"""Retrospective FLYORIGIN. Distinguish changing a holder from keeping the initial one."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from itertools import chain
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_flytale_public import truth
import flytaler_cases as d

def ways(path):
    bags=tuple(v for v in path if v<15)
    return dict(initial=(),target=bags,coats=tuple(v-15 for v in path if v>=15),
                both=tuple(v%15 for v in path),backwards=bags[::-1],
                first=bags[:1],last=bags[-1:],ending=path[-1:])


@lru_cache(None)
def labels(panel):
    if panel in d.FRESH:pairs=d.pairs()
    else:
        pairs=[v[:2]for v in d.build(96 if panel=="far"else 12)]
        if panel in ("opposite","canonical"):
            pairs=[(x[:-1]+(x[-1]%15,),x[:-1]+(x[-1]%15+15,))for x,_ in pairs[:24]]
    return {name:truth([(ways(x)[name],ways(y)[name])for x,y in pairs])for name in ways(())}


def collect():
    groups=defaultdict(list)
    for z in chain(table("flytale","groups"),table("flytaler","groups")):
        if z["mode"]=="ideal":continue
        key=(z["seed"],z["arm"],z["mode"],z.get("course","plain"),z["panel"])
        groups[key].append(z)
    result=defaultdict(list)
    for (i,a,m,c,p),rows in sorted(groups.items()):
        tag=dict(seed=i,arm=a,mode=m,course=c,panel=p)
        assert [v["j"]for v in rows]==list(range(len(rows)))
        y=labels(p)
        for field in ("before","answer"):
            choices=[v[field]for v in rows]
            gold=y["target"]
            assert gold==[v["target"]for v in rows]
            assert all(v=="abcdefabcdef"for v in y["initial"])
            match={key:{j for j,(t,x)in enumerate(zip(target,choices))if t==x}for key,target in y.items()}
            votes=list(zip("".join(gold),"".join(y["initial"]),"".join(choices)))
            assert len(votes)==12*len(rows)
            count=lambda rule:sum(rule(g,v,z)for g,v,z in votes)
            stay=count(lambda g,v,z:g==v)
            move=len(votes)-stay
            right=count(lambda g,v,z:g==z)
            correct=count(lambda g,v,z:g!=v and g==z)
            kept=count(lambda g,v,z:g==v and z==g)
            stale=count(lambda g,v,z:g!=v and z==v)
            same=count(lambda g,v,z:z==v)
            blank=count(lambda g,v,z:z=="x")
            assert correct+kept==right and same==kept+stale
            assert right+stale+blank<=len(votes)
            stamp=dict(**tag,field=field)
            result["panels"].append(dict(**stamp,groups=len(rows),n=len(votes),right=right,moved=move,
                moved_right=correct,stayed=stay,stayed_right=kept,initial=same,stale=stale,
                tie=blank,full=len(match["target"]),frozen=len(match["initial"])))
            for k,hyp in y.items():
                hits=match[k]
                others=set().union(*(w for u,w in match.items()if u!=k))
                have=sum(g!=q for g,q in zip(gold,hyp))
                result["patterns"].append(dict(**stamp,rule=k,matches=len(hits),
                    only=len(hits-others),different=have,misleading=len(hits-match["target"]),
                    agree=sum(t==b for t,b in zip("".join(hyp),"".join(choices)))))
    return result


def emit():
    import report
    z=collect()
    for name,data in z.items():
        for j in range(0,len(data),2200):
            report.output("flyorigin_%s_%03d.csv"%(name,1+j//2200),data[j:j+2200])
    print("FLYORIGIN",len(z["panels"]),len(z["patterns"]))


def check():
    assert not sys.flags.optimize
    z=collect()
    for k in z:assert z[k]==list(table("flyorigin",k))
    for v in z["panels"]:
        if v["course"]=="plain"and v["panel"]=="combined"and v["arm"]=="slots"and v["mode"]=="hard"and v["field"]=="answer":
            assert v["moved"]==466
            if v["seed"]in (1,2):
                assert v["stale"]==466 and v["moved_right"]==0 and v["frozen"]==48
    print("FLYORIGIN",len(z["panels"]),len(z["patterns"]))


if __name__=="__main__":
    assert sys.argv[1:]in (["--public"],["--build"])
    check()if sys.argv[1]=="--public"else emit()
