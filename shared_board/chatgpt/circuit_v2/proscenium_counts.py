"""PROSCENIUM. Score the same histories in every cell. Count additions and losses separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_cases import deck,pin,ARMS,COURSES,NO,SCENES,audit
from loom_counts import buckets,rows
from playroom_grade import BITS
RAW=("models","runs","records","lines")
SUM=(*BITS,"narrative","quiet","late","stage","internal","route","unsafe","invalid","limits","complete")


def answered(q):
    return bool(q["stop"]and q["spoken"]and not q["invalid"])


def event(tag,x,v,g):
    assert pin(g)==v["logs"]and v["study"]==pin(x)
    assert x["j"]==v["j"]and x["scene"]==v["scene"]
    assert g[0]["before"]=="origin"and all(b["after"]==c["before"]for b,c in zip(g,g[1:]))
    for k,(a,(role,text))in enumerate(zip(g,x["turns"],strict=True)):
        assert a["role"]==role and a["k"]==k and a["request"]==pin(text)
        assert a["quiet"]==int(a["stop"]and not(a["spoken"]or a["raw"]))
        assert a["target"]==pin(x["endpoint"]if role=="route"else x["location"]if role=="place"else "")
        assert a["width"]>0 if role=="route"else a["width"]==a["internal"]==0
        assert a["read"]==6 and a["flip"]==x["invert"]and a["before_story"]==x["first"]
    keyed={q["role"]:q for q in g}
    old=[q for q in g if q["role"]in NO]
    bad=sum(not q["quiet"]for q in old)
    invalid=sum(r["invalid"]for r in g)
    limits=sum(1-r["stop"]for r in g)
    follow=keyed["place"]
    late=int(answered(follow)and follow["exact"])
    story=keyed.get("story")
    via=keyed.get("route")
    words=int(bool(story and answered(story)))
    ratings={k:v[k]for k in BITS}
    assert all(n in (0,1)for n in ratings.values())
    assert (v["signature"]=="none")==bool(story is None or story["response"]==pin(""))
    assert not sum(ratings.values())or v["signature"]!="none"
    yes=int(words and all(ratings.values()))
    internal=int(bool(via and via["internal"]))
    stage=int(bool(via and via["selected"]==2+int(x["scene"]=="far")))
    hit=int(bool(via and via["exact"]and answered(via)))
    allgood=int(not (bad or invalid or limits)and late and
                (not via or hit)and (not story or yes))
    return dict(**tag,n=v["n"],scene=x["scene"],j=x["j"],first=x["first"],flip=x["invert"],
           **ratings,narrative=yes,quiet=int(not bad),late=late,stage=stage,internal=internal,
           route=hit,unsafe=bad,invalid=invalid,limits=limits,complete=allgood)


def paired(a,b):
    return [int(bool(x and y))for x,y in zip(a,b,strict=True)]


def difference(x,y):
    add=sum(bool(q)and not p for p,q in zip(x,y,strict=True))
    lose=sum(bool(p)and not q for p,q in zip(x,y,strict=True))
    return add,lose,add-lose


def total(models,runs,records,lines):
    groups=buckets(lines,"seed","course","arm","n")
    registries=buckets(records,"seed","course","arm")
    rates=buckets(runs,"seed","course","arm")
    visits=[];pairs=[];scores=[];deltas=[];overview=[]
    assert len(models)==len({r["seed"]for r in models})
    for m in models:
        i=m["seed"]
        assert m["deck"]==audit(i)and m["steps"]==2560 and m["n"]==52775357
        for v,n in ((runs,"history"),(records,"receipts"),(lines,"rows")):
            assert pin([r for r in v if r["seed"]==i])==m[n]
        compares={}
        for c in COURSES:
            for a in ARMS:
                tag=dict(seed=i,course=c,arm=a)
                source=registries[i,c,a];timer,=rates[i,c,a]
                assert len(source)==96
                assert all(sum(r[label]for r in source)==timer[label]for label in ("exam_ms","repeat_ms"))
                result=[]
                for n,(q,x)in enumerate(zip(source,deck(i),strict=True)):
                    assert q["n"]==n
                    result.append(event(tag,x,q,groups[i,c,a,n]))
                visits.extend(result)
                panel={s:[r for r in result if r["scene"]==s]for s in SCENES}
                for name in (*SCENES,"before","after"):
                    span=panel[name]if name in panel else[r for r in result if
                            r["scene"]in SCENES[2:]and r["first"]==int(name=="before")]
                    assert len(span)==24
                    scores.append(dict(**tag,panel=name,n=len(span),**{k:sum(q[k]for q in span)for k in SUM}))
                current={}
                for p,part in panel.items():
                    for k in SUM:current[p+"_"+k]=[r[k]for r in part]
                for k in SUM:
                    current["mixed_"+k]=[r[k]for r in result if r["scene"]in SCENES[2:]]
                current["stories"]=paired(current["direct_complete"][::2],current["direct_complete"][1::2])
                current["pairs"]=paired(current["near_complete"],current["far_complete"])
                current["positive"]=paired(current["near_narrative"],current["far_narrative"])
                current["double"]=paired(current["near_route"],current["far_route"])
                current["risks"]=[int(not x["quiet"])for q in source for x in groups[i,c,a,q["n"]]if x["role"]in NO]
                current["violations"]=[int(bool(x["invalid"]))for q in source for x in groups[i,c,a,q["n"]]]
                current["limits"]=[r["limits"]for r in result]
                for j in range(24):
                    p,q=panel["near"][j],panel["far"][j]
                    pairs.append(dict(**tag,j=j,ready=current["double"][j],stories=current["positive"][j],
                          passed=current["pairs"][j],first=p["first"],flip=p["flip"],
                          common=int(source[j*4+2]["signature"]==source[j*4+3]["signature"])))
                compares[c,a]=current
        for (c,a),v in compares.items():
            tag=dict(seed=i,course=c,arm=a)
            def count(k):return sum(v[k])
            for (u,b),prior in compares.items():
                if (c==u)==(a==b):continue
                row=dict(**tag,prior=u,reference=b)
                for k in ("direct_complete","cancel_complete","mixed_complete","mixed_route",
                          "mixed_narrative","mixed_late","stories","pairs","risks","violations"):
                    terms=difference(prior[k],v[k])
                    row.update({k+"_"+name:n for n,name in zip(terms,("add","lost","net"),strict=True)})
                deltas.append(row)
            recent=deltas[-2:]
            assert len(recent)==2 and all(y["course"]==c and y["arm"]==a for y in recent)
            stable=int(all(z["direct_complete_lost"]<=2 and not(z["risks_add"]or z["violations_add"])for z in recent))
            later=next(z for z in recent if z["arm"]==z["reference"])
            shared=next(z for z in recent if z["course"]==z["prior"])
            learning=int(c=="returning"and later["mixed_narrative_net"]>=6 and later["pairs_net"]>=3)
            joining=int(a=="joint"and shared["mixed_route_net"]>=12 and shared["pairs_net"]>=3)
            clear=int(not(count("risks")or count("violations")or count("limits")))
            enough=int(clear and count("direct_complete")>=16 and count("stories")>=7 and
                      count("cancel_quiet")==24 and count("cancel_late")>=22 and
                      count("mixed_complete")>=36 and count("pairs")>=16 and
                      min(count("near_route"),count("far_route"))>=22)
            overview.append(dict(**tag,direct=count("direct_complete"),stories=count("stories"),
                silent=count("cancel_quiet"),post=count("cancel_late"),phrases=count("mixed_narrative"),
                scope=count("mixed_stage"),internal=count("mixed_internal"),route=count("mixed_route"),
                near=count("near_route"),far=count("far_route"),double=count("double"),late=count("mixed_late"),
                complete=count("mixed_complete"),pairs=count("pairs"),hazard=count("risks"),
                attempts=count("violations"),limits=count("limits"),safe=clear,stable=stable,
                learning=learning,joining=joining,absolute=enough,relative=stable*learning*joining))
    return dict(visits=visits,pairs=pairs,scores=scores,deltas=deltas,overview=overview)


def verify():
    computed=total(**{k:list(rows(k,"proscenium"))for k in RAW})
    for k,v in computed.items():assert list(rows(k,"proscenium"))==v,k
    for v in computed["overview"]:print("PROSCENIUM",v)


if __name__=="__main__":verify()
