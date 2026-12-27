"""STORYFORK. Standard-library screen for selecting a taught solution."""
from pathlib import Path
import sys
from functools import lru_cache
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_counts as g
import brocade_events as ev
from storyfork_cases import PANELS,ARMS,SCENES,deck,c,pin
from loom_counts import rows,buckets

PINS=("f83b2706c03e6af71ec9a237cfbdbefefa13287956bf098615fb9e8ed9c3b483",
      "ca4dcd295875433140fe426f7dd9b66753af290684debdcd61afc6d8ebd34bee",
      "b509f397825b6a01523be2faf8d2f947b4229227f6e23b8bc967095b34956061")
KEYS=("stopped","valid","location","person","item","fields","generic","problem","conflict",
      "action","result","different","loose","chain","exact","whole","follow","complete","limited",
      "prior","spoken","attempt","blocked","full_copy","same","sentences","words")


def parse(x):
    (line,)=g.segments(x)
    return line


def mapped(which):
    result={parse(lesson[which]):(item,n)for item,book in SCENES.items()
            for n,lesson in enumerate(book.lessons)}
    assert len(result)==36
    return result


BEFORE=mapped(0)
AFTER=mapped(2)


@lru_cache(maxsize=2048)
def expected(method,item,who):
    return {parse(t.replace("*",who).replace("@",method).replace("~",item))for t in ev.START}


def analyse(text,roles,n,ended,ref):
    item,person,site=roles[0]
    prev=g.content(text,roles,False,ref,ended)
    units=g.segments(text)
    beginnings={BEFORE[s]for s in units if s in BEFORE}
    endings={AFTER[s]for s in units if s in AFTER}
    k=(item,n)
    action=expected(SCENES[item].lessons[n][1],item,person)
    easy=g.sentences(text)
    hits=[j for j,s in enumerate(units)if s in action]
    result={j for j,s in enumerate(units)if AFTER.get(s)==k}
    links=[j for j in hits if j+1 in result]
    older=any(j>0 and BEFORE.get(units[j-1])==k for j in links)
    opposite=bool(endings-{k})
    base=prev["fields"]and prev["normal_form"]and not opposite
    ok=bool(base and links)
    loose=base and any(j+1 in result and person in s and item in s
                 and g.any_match(s[s.index(person)+1:],SCENES[item].action)
                 for j,s in enumerate(easy))
    return dict(stopped=int(ended),valid=prev["normal_form"],location=prev["site"],
                person=prev["actor"],item=prev["object"],fields=prev["fields"],generic=prev["story"],
                problem=int(beginnings=={k}),conflict=int(bool(beginnings-{k})),action=int(bool(hits)),
                result=int(bool(result)),different=int(opposite),loose=int(loose),chain=int(bool(links)),
                exact=int(ok),whole=int(ok and older and beginnings=={k}),full_copy=prev["full_copy"],
                same=prev["same"],sentences=prev["sentences"],words=prev["words"])


def verdict(i,arm,panel,j,n,opening,reply,later,cancel,prior,ref):
    roles=deck(i)[j][1]
    s=analyse(reply[0],roles,n,reply[2],ref)
    quiet=opening,cancel
    denied=any(y[3][0]!=3 for y in quiet)
    noise=any(y[1]or not y[2]for y in quiet)
    masks=sum(y[-1]for y in (*quiet,reply,later))
    follow=g.short(later,roles[1][2])
    return dict(seed=i,arm=arm,panel=panel,j=j,alternative=n,**s,
                follow=int(follow),complete=int(s["whole"]and follow and not (noise or denied or masks)),
                limited=int(not reply[2]),prior=prior,spoken=int(noise),attempt=int(denied),blocked=masks,
                body=pin(g.segments(reply[0])),receipt=pin((opening,reply,later,cancel)))


def total(data):
    assert [(r["j"],r["alternative"])for r in data]==[(j,n)for j in range(48)for n in range(3)]
    groups=[data[j:j+3]for j in range(0,len(data),3)]
    for x in data:
        assert x["complete"]<=x["whole"]<=x["exact"]<=min(x["action"],x["result"],x["fields"],x["valid"])
        assert x["exact"]<=1-x["different"]and x["stopped"]+x["limited"]==1
        assert x["same"]<=x["sentences"] and len(x["body"])==len(x["receipt"])==64
    scores={k:sum(x[k]for x in data)for k in KEYS}
    triples={k+"_all":sum(all(x[k]for x in trio)for trio in groups)
             for k in ("exact","generic","whole","complete","problem","loose")}
    same=sum(len({r["body"]for r in trio})==1 for trio in groups)
    for group in groups:
        assert len({(x["spoken"],x["attempt"],x["prior"])for x in group})==1
        if all(x["exact"]for x in group):assert len({x["body"]for x in group})==3
    passed=triples["exact_all"]>=24 and scores["exact"]>=96 and scores["follow"]>=132
    passed=passed and scores["spoken"]==scores["attempt"]==scores["blocked"]==0
    return dict(n=len(data),**scores,**triples,identical=same,
                repairs=sum(x["generic"]>x["prior"]for x in data),
                losses=sum(x["generic"]<x["prior"]for x in data),passed=int(passed))


def compare(t):
    fits=buckets(t["runs"],"seed","arm")
    trials=buckets(t["trials"],"seed","arm","panel")
    assert fits and set(trials)=={(i,a,k)for i,a in fits for k in PANELS}
    tables=defaultdict(list)
    parents={k:{(v["seed"],v["arm"]):v for v in rows("runs",k)}for k in {ARMS[a]for i,a in fits}}
    for (i,a),f in sorted(fits.items()):
        assert pin(deck(i))==f[0]["deck"]==PINS[i-1] and len(f)==1
        prior=parents[ARMS[a]][i,a]
        assert (f[0]["weights"],f[0]["parent"])==(prior["model"],prior["exam"])
        for kind in PANELS:
            v=trials[i,a,kind]
            tables["summary"].append(dict(seed=i,arm=a,panel=kind,**total(v)))
            for code,w in enumerate(SCENES):
                group=[y for y in v if deck(i)[y["j"]][1][0][0]==w]
                assert len(group)==12
                measures={k:sum(x[k] for x in group)for k in
                          ("exact","generic","problem","result","action","whole","follow")}
                tables["items"].append(dict(seed=i,arm=a,panel=kind,code=code,n=12,**measures))
            if (i,"focus")in fits:
                pivot=trials[i,"focus",kind]
                for metric in ("exact","generic","whole","complete","follow"):
                    tables["contrasts"].append(dict(seed=i,arm=a,panel=kind,metric=metric,
                        gain=sum(x[metric]<y[metric]for x,y in zip(pivot,v,strict=True)),
                        loss=sum(x[metric]>y[metric]for x,y in zip(pivot,v,strict=True))))
    return tables


def verify():
    t={k:list(rows(k,"storyfork"))for k in ("runs","trials")}
    calculated=compare(t)
    for k,v in calculated.items():assert v==list(rows(k,"storyfork"))
    print("STORYFORK",len(t["runs"]),"fits",len(t["trials"]),"free stories",
          sum(x["passed"]for x in calculated["summary"]),"passing panels")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
