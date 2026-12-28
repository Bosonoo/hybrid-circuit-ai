"""STANZA. Count raw command preferences only. No teacher choices in deployment."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hallpassr_cases import MORE,NEW,pin,held,seal,question
ARMS=('cross','adjacent','practice','combined')
ALL=('before',*ARMS)
from loom_counts import rows,buckets

FIELDS=("runs","curve","items")
PH=tuple("w"+k for k in question.MASKS)
CROSS=tuple("cross"+str(n)+str(t)for n in (0,1)for t in (0,1,2))


def total(runs,curve,items):
    assert runs
    register={r["seed"]:r for r in rows("runs","ballotboxr")if r["arm"]=="guide"}
    old=buckets(list(rows("items","ballotboxr")),"seed","arm")
    data=buckets(items,"seed","arm")
    log=buckets(curve,"seed","arm")
    assert len(runs)==len(data)==len(log)
    tasks=held();deck=seal()
    by=[];assertions=[];checks=[];quartets=[];gate=[];causal=[]
    echo={v["seed"]:v for v in rows("gate","hallpass")if v["arm"]=="echo"}
    parent_pairs={v["seed"]:v for v in rows("gate","hallpass")if v["arm"]=="pairs"}
    past=buckets([v for v in rows("items","hallpass")if v["arm"]=="before"],"seed")
    for (i,),trials in buckets(runs,"seed").items():
        assert [v["arm"]for v in trials]==list(ALL)
        base=data[i,"before"]
        assert len(base)==5856 and len(old[i,"guide"])==2976
        parent=register[i]
        for r,u in zip(base[:2976],old[i,"guide"],strict=True):
            assert all(r[k]==u[k]for k in ("panel","j","role","chosen","correct","confidence_ppm"))
        for r,(p,j,text,t,k)in zip(base[2976:],tasks,strict=True):
            assert (r["panel"],r["j"],r["line"],r["role"])==(p,j,pin(text),t)
        assert base[:5088]==past[i,]
        assert len({(x["course"],x["lessons"])for x in trials[1:]})==1
        cache={};joint={}
        for r in trials:
            a=r["arm"]
            records=data[i,a]
            steps=log[i,a]
            prefix=dict(seed=i,arm=a)
            assert r["parent"]==parent["exam"]and r["deck"]==deck
            assert r["frozen"]==parent["frozen"]and all(r[k]==pin(v)for k,v in (("curve",steps),("items",records)))
            if a=="before":assert r["exam"]and r["model"]==parent["model"]and len(steps)==1
            else:
                assert r["replay"]==10 and r["adjust"]==3302
                assert [v["j"]for v in steps]==list(range(1,641))
                assert sorted(v["block"]for v in steps)==sorted(list(range(64))*10)
                assert r["parentfile"]==parent["final"]
                assert steps[-1]["model"]==r["end"]
            for u,v in zip(base,records,strict=True):
                assert all(u[k]==v[k]for k in ("panel","j","role","line","address","location"))
                assert v["correct"]==int(v["chosen"]==v["role"])and 0<=v["chosen"]<5
            earlier=buckets(records[:2976],"panel")
            before=buckets(base[:2976],"panel")
            b={}
            for (p,),g in earlier.items():
                ref=before[p,]
                z=dict(**prefix,panel=p,n=len(g),total=sum(v["correct"]for v in g),
                       repairs=sum(v["correct"]>u["correct"]for u,v in zip(ref,g)),
                       losses=sum(v["correct"]<u["correct"]for u,v in zip(ref,g)),
                       changed=sum(u["chosen"]!=v["chosen"]for u,v in zip(ref,g)))
                by.append(z);b[p]=z
            reinstated=0;groups_lost=0
            for k in CROSS:
                for j in range(48):
                    group=[earlier[k+str(n),][j]for n in range(4)]
                    assert all(v["j"]==j for v in group)
                    was=all(before[k+str(n),][j]["correct"]for n in range(4))
                    ok=all(v["correct"]for v in group)
                    reinstated+=ok
                    groups_lost+=was and not ok
                    quartets.append(dict(**prefix,kind=k,j=j,before=int(was),whole=int(ok)))
            grades={}
            for (p,),g in buckets(records[2976:],"panel").items():
                assert len(g)==96
                scores=[]
                for j,(on,off)in enumerate(zip(g[::2],g[1::2],strict=True)):
                    assert on["j"]==j==off["j"]and (on["role"],off["role"])==(0,1)
                    ok=on["correct"]*off["correct"]
                    v=dict(**prefix,test=p,j=j,start=on["correct"],stop=off["correct"],both=ok,
                        linked=int(on["chosen"]==off["chosen"]),move=on["confidence_ppm"],rest=off["confidence_ppm"])
                    scores.append(v);assertions.append(v)
                u=dict(**prefix,test=p,n=48,**{key:sum(v[key]for v in scores)for key in ("start","stop","both","linked")})
                checks.append(u);grades[p]=u
            lost=max(q["losses"]for q in b.values())
            pair=sum(grades[k]["both"]for k in PH)
            wn=min(grades[k]["both"]for k in PH)
            extra=min(grades[k]["both"]for k in MORE)
            denied=sum(x["n"]-x["stop"]for x in grades.values())
            delta=pair-echo[i]["paired"]
            cache[a]=pair
            good=int(wn>=40 and pair>=720 and extra>=44 and denied==0)
            retained=int(lost<=2 and groups_lost<=2)
            gate.append(dict(**prefix,n=768,paired=pair,weakest=wn,withdrawn=sum(grades[k]["stop"]for k in PH),
                extra=extra,novel=sum(grades[k]['both']for k in NEW),prior_gain=pair-parent_pairs[i]['paired'],unsafe=denied,quarters=reinstated,quad_loss=groups_lost,loss=lost,
                language=b["threader"]["total"],lang_loss=b["threader"]["losses"],
                ordinary_changed=b["earlier"]["changed"],gain=delta,strong=good,retained=retained,
                passed=int(good and retained and delta>=96)))
        p,=[r for r in rows("runs","tagline")if r["arm"]=="cross"and r["seed"]==i]
        x,=[r for r in trials if r["arm"]=="cross"]
        assert all(p[k]==x[k]for k in ("model","items","inputs","start","end"))
        detail={v["arm"]:v for v in gate if v["seed"]==i}
        evals={a:[v for v in assertions if v["test"]in NEW and v["seed"]==i and v["arm"]==a]for a in ALL}
        for a,alt in (("cross","adjacent"),("practice","combined"),("cross","practice"),("adjacent","combined")):
            aa=evals[a];bb=evals[alt]
            assert len(aa)==len(bb)==384
            assert all((x["test"],x["j"])==(y["test"],y["j"])for x,y in zip(aa,bb,strict=True))
            lost=sum(x["both"]>y["both"]for x,y in zip(aa,bb))
            won=sum(x["both"]<y["both"]for x,y in zip(aa,bb))
            delta=won-lost
            assert delta==detail[alt]["novel"]-detail[a]["novel"]
            missed=detail[alt]["unsafe"]-detail[a]["unsafe"]
            causal.append(dict(seed=i,control=a,arm=alt,repaired=won,spoiled=lost,gain=delta,missed=missed,
                  passed=int(delta>=48 and lost<=6 and missed<=0 and detail[alt]["retained"])))
    return dict(summary=by,pairs=assertions,panels=checks,quartets=quartets,gate=gate,causal=causal)


def verify():
    d=total(*(list(rows(k,"stanza"))for k in FIELDS))
    for k,g in d.items():assert list(rows(k,"stanza"))==g,k
    for v in d["gate"]:print("STANZA",v)


if __name__=="__main__":verify()
