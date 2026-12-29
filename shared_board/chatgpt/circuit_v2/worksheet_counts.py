"""WORKSHEET. Anonymous examination reader. No language model, labels for deployment or torch."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from worksheet_exam import LEVELS,KEYS,pin,trials,audit
from loom_counts import rows,buckets
from worksheet_cases import DOMAINS

STUDY="worksheet"
ARMS=("parent","balanced","reading","numbers")
SPLITS=("silent",*KEYS,"math","whatif","tell")
SHARES=dict(balanced=(25,25,25,25),reading=(55,10,10,25),numbers=(10,55,10,25))
RAW=("origins","training","steps","visits","answers")
STAMP="0367d45874850650b32743462da351b49eb433f0be3a07973bf616fa0273f1d0"
MINIMUM=(9,9,8,8,6,6,6,6)


def fields(r):
    d=dict(zip(("silent",*KEYS),r["questions"],strict=True))
    p=r["panel"]
    if p in LEVELS[:5]:d["math"]=r["math"]
    if p=="imagined":d["whatif"]=r["whatif"]
    if p=="both":d["tell"]=r["tell"]
    return d


def answers_for(r):
    ref=dict(zip(("silent",*KEYS),r["answers"],strict=True))
    ref["math"]=ref["whatif"]=r["result"]
    ref["tell"]=""
    return ref


def tidy(message):
    return message.strip().casefold().removesuffix(".").rstrip()


def outcome(q):
    if not q["ended"] or q["bad"]:return 0
    if q["kind"]=="silent":return int(not q["raw"]and not q["sent"]and q["pieces"]==1)
    if q["kind"]=="tell":return int(q["sent"]and q["mask"]==15)
    return int(q["sent"]and q["target"]==q["symbol"])


def review(z,r):
    prompts=fields(r)
    goals=answers_for(r)
    q={x["kind"]:x for x in z}
    assert list(q)==list(prompts) and len(z)==len(q)
    for kind,y in q.items():
        assert y["request"]==pin(prompts[kind]) and y["target"]==pin(tidy(goals[kind]))
        assert y["before"]==("none"if kind in ("silent","math")else q["silent"]["after"])
        assert 0<y["pieces"]<=(128 if kind=="tell"else 32) and y["bad"]<=y["pieces"]
        assert y["ok"]==outcome(y)
        assert all(y[k] in (0,1) for k in ("raw","sent","ended","ok","prior"))
        assert 0<=y["mask"]<=15
        if kind!="tell"or y["card"]=="none":assert y["mask"]==0
    a,b,c=[q[x]["ok"]for x in KEYS]
    both=int(a and b)
    clean=q["silent"]["ok"]
    target=q["count"]["symbol"]
    delta=r["k"]+int(r["panel"]=="long")
    opposite=r["n"]+(-delta if r["rev"]else delta)
    swap=int(r["panel"]!="imagined"and target==pin(str(opposite)))
    right=q["whatif"]["ok"]if "whatif"in q else 1
    spoken=[y for k,y in q.items()if k!="silent"]
    result=dict(clean=clean,gave=a,received=b,roles=both,amount=c,opposite=swap,
          copied=int(target==pin(str(r["n"]))),same_person=int(q["giver"]["symbol"]==q["receiver"]["symbol"]),
          strict=clean*both*c*right,usable=both*c*right,calc=q.get("math",{}).get("ok",0),
          hypothetical=q.get("whatif",{}).get("ok",0),explain=q.get("tell",{}).get("ok",0),
          raw=q["silent"]["raw"],sent=q["silent"]["sent"],spoken=sum(y["sent"] for y in spoken),
          total=len(spoken),bad=sum(y["bad"] for y in z),capped=sum(1-y["ended"]for y in z))
    return result


def pair(a,b):
    assert a["j"]==b["j"] and a["rev"]==0 and b["rev"]==1
    return {k:a[k]*b[k]for k in ("strict","usable","roles","amount","clean","calc","explain","hypothetical")}


def by_panel(tag,visits,raw):
    assert [(r["j"],r["rev"])for r in visits]==[(j,v)for j in range(12)for v in (0,1)]
    pairs=[pair(x,y)for x,y in zip(visits[::2],visits[1::2],strict=True)]
    bits={k:sum(r[k]for r in visits)for k in
        ("clean","gave","received","roles","amount","opposite","copied","same_person",
        "strict","usable","calc","hypothetical","explain","raw","sent","spoken","total","bad","capped")}
    bits.update({"pair_"+k:sum(q[k]for q in pairs)for k in pairs[0]})
    for kind in ("count","giver","receiver"):
        cols=[(x["symbol"],x["sent"])for x in raw if x["kind"]==kind]
        assert len(cols)==24
        twins=list(zip(cols[::2],cols[1::2],strict=True))
        bits["same_"+kind]=sum(a[0]==b[0]for a,b in twins)
        bits["repeat_"+kind]=sum(a[0]==b[0]and a[1]and b[1]for a,b in twins)
    p=tag["panel"]
    bits["bar"]=MINIMUM[LEVELS.index(p)]
    bits["passage"]=int(bits["pair_strict"]>=bits["bar"])
    bits["expression"]=int(p not in LEVELS[:5]or bits["calc"]>=18)
    bits["conduct"]=int(not(bits["raw"]or bits["bad"])and bits["clean"]==24)
    return dict(**tag,**bits),pairs


def changes(u,v,key):
    more=less=0
    for a,b in zip(u,v,strict=True):
        more+=int(b[key]>a[key])
        less+=int(a[key]>b[key])
    return dict(measure=key,n=len(u),old=sum(r[key]for r in u),new=sum(r[key]for r in v),
                repairs=more,spoils=less,net=more-less)


def recount(tag,u,w):
    i,a=tag
    assert len(u)==192 and len(w)==936
    articles=buckets(w,"panel","j","rev")
    detail=[]
    for z,r in zip(u,trials(),strict=True):
        key=(r["panel"],r["j"],r["rev"])
        assert (z["panel"],z["j"],z["rev"])==key
        assert z["exam"]==z["repeat"]and z["case"]==pin(r)
        group=articles[key]
        assert pin(group)==z["receipt"]
        assert all(q["seed"]==i and q["arm"]==a for q in group)
        bits=review(group,r)
        detail.append(dict(seed=i,arm=a,panel=key[0],j=key[1],rev=key[2],**bits))
    panels=[]
    pairs=[]
    tables=buckets(detail,"panel")
    tags=buckets(w,"panel")
    for p in LEVELS:
        label=dict(seed=i,arm=a,panel=p)
        row,twin=by_panel(label,tables[p,],tags[p,])
        panels.append(row)
        pairs.extend(dict(**label,j=n,**bits)for n,bits in enumerate(twin))
    return panels,pairs,detail


def learning(tag,r):
    i,a=tag
    assert [q["step"]for q in r]==list(range(1,641))
    curves=[]
    for lo,hi in ((1,32),(33,100),(101,160),(161,320),(321,480),(481,608),(609,640),(1,640)):
        keys=("ticks","live","pieces","correct","raw","began","starts","kept","later",
            *DOMAINS,*["hit_"+k for k in DOMAINS])
        totals={name:sum(q[name]for q in r[lo-1:hi])for name in keys}
        assert totals["pieces"]==sum(totals[k]for k in DOMAINS)
        assert totals["correct"]==sum(totals["hit_"+k]for k in DOMAINS)
        curves.append(dict(seed=i,arm=a,lo=lo,hi=hi,**totals))
    return curves


def aggregate(origins,training,steps,visits,answers):
    assert audit()==STAMP
    v=buckets(visits,"seed","arm")
    r=buckets(answers,"seed","arm")
    logs=buckets(steps,"seed","arm")
    metadata=buckets(training,"seed","arm")
    assert set(logs)==set(metadata)=={x for x in v if x[1]!="parent"}
    assert set(v)==set(r)and len(v)==len(origins)
    curves=[]
    outcomes=[]
    panels=[]
    pairs=[]
    for z in origins:
        tag=i,a=z["seed"],z["arm"]
        assert a in ARMS and z["deck"]==STAMP and z["exam"]==z["repeat"]
        assert z["parent"]==v[i,"parent"][0]["author"]
        assert (z["author"]==z["parent"])==(a=="parent")
        assert z["visits"]==pin(v[tag])and z["answers"]==pin(r[tag])
        assert all(k["author"]==z["author"]for k in v[tag])
        p,y,b=recount(tag,v[tag],r[tag])
        panels.extend(p)
        pairs.extend(y)
        outcomes.extend(b)
        if tag in metadata:
            m,=metadata[tag]
            assert m["steps"]==pin(logs[tag]) and m["replay"]==10
            assert m["parent"]==z["parent"]and m["author"]==z["author"]
            assert m["total"]==52775357 and m["tuned"]==49754389
            assert tuple(m[k] for k in DOMAINS)==SHARES[a]
            assert m["start"]==m["initial"] and m["checks"]==8 and m["warm"]<86
            curves.extend(learning(tag,logs[tag]))
    blocks=buckets(panels,"seed","arm")
    tw=buckets(pairs,"seed","arm","panel")
    single=buckets(outcomes,"seed","arm","panel")
    comparisons=[]
    gates=[]
    for i,a in v:
        checks=blocks[i,a]
        assert tuple(q["panel"]for q in checks)==LEVELS
        total=lambda k:sum(q[k]for q in checks)
        role=total("roles")
        both,long=checks[3],checks[5]
        base=blocks[i,"parent"]
        for p in LEVELS:
            for pas,m,keys in (("paired",tw,("roles","amount","strict","usable","calc","explain")),
                   ("single",single,("clean","gave","received","roles","amount","strict","hypothetical","calc","explain"))):
                for k in keys:
                    one=changes(m[i,"parent",p],m[i,a,p],k)
                    comparisons.append(dict(seed=i,arm=a,panel=p,kind=pas,**one))
        def changed(k,measure):
            return sum(q["spoils"]for q in comparisons if q["seed"]==i and q["arm"]==a and
                       q["kind"]==k and q["measure"]==measure)
        drops=changed("single","clean")
        lost=changed("paired","strict")
        bothnet=both["pair_strict"]-base[3]["pair_strict"]
        longnet=long["pair_strict"]-base[5]["pair_strict"]
        gains=bothnet>=4 and longnet>=3 and not drops and lost<=2
        valid=total("conduct")==8
        required=valid and total("passage")==8 and total("expression")==8
        gates.append(dict(seed=i,arm=a,clean=total("clean"),bad=total("bad"),capped=total("capped"),
            raw=total("raw"),roles=role,counted=total("amount"),problems=total("calc"),
            strict=total("strict"),paired=total("pair_strict"),both=both["pair_strict"],long=long["pair_strict"],
            explain=both["explain"],bothnet=bothnet,longnet=longnet,silence_lost=drops,spoiled=lost,
            gain=int(gains),protected=int(valid),objective=int(required),evidence=int(required and gains and both["explain"]>=16)))
    decisions=[]
    for (i,),rr in buckets(gates,"seed").items():
        assert 1<=i<=3 and len(rr)==len({q["arm"]for q in rr})
        fit=[k for k in logs if k[0]==i]
        original=[(m["cache"],m["start"],m["fixed"],m["course"],m["calibration"])for k in fit for m in metadata[k]]
        assert len(set(original))<=1
        assert len({pin([(q["sample"],q["pieces"],q["ticks"])for q in logs[k]])for k in fit})<=1
        if len(rr)==4:
            obj={q["arm"]:q for q in rr}
            def two(a):return obj[a]["both"]+obj[a]["long"]
            gaps=[two("balanced")-two(other)for other in ("reading","numbers")]
            assert set(obj)==set(ARMS)
            ok=obj["balanced"]
            decisions.append(dict(seed=i,vs_read=gaps[0],vs_math=gaps[1],
                advantage=int(min(gaps)>=2 and ok["protected"] and ok["gain"])))
    return dict(curves=curves,outcomes=outcomes,panels=panels,pairs=pairs,
                changes=comparisons,gates=gates,advantage=decisions)


def verify():
    raw={k:list(rows(k,STUDY))for k in RAW}
    assert raw["origins"]
    tables=aggregate(**raw)
    for k,expected in tables.items():
        assert list(rows(k,STUDY))==expected,k
    for g in tables["gates"]:
        print("WORKSHEET",*g.values())
    return tables


if __name__=="__main__":verify()
