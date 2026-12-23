"""Independent public recount of request learning, packaging and actuator effects."""
from collections import defaultdict
from pathlib import Path
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_samewindow_public import key,table,verify,visit

ROOT=Path(__file__).resolve().parent/"metrics"
ARMS="actual refresh lesson sham gru grefresh glesson gsham".split()


def records(name):
    return list(table(*name.split("_",1)))


def numeric(pairs):
    return {k:(int(v) if v.isdigit()else v)for k,v in pairs.items()}


def rollout():
    seen=set()
    results=records("lifecase_checks")
    for p in records("lifecase_packs"):
        tag=key(p)
        assert tag not in seen
        seen.add(tag)
        assert len(p["checkpoint"])==64 and 0<p["fvalues"]*4<p["size"]<300*2**20
        for mode in ("samewindow","airlock"):
            old={visit(x):x for x in table(mode,"visits")}
            for n in (4,16):
                group=[x for x in results if key(x)==tag and x["mode"]==mode and x["stage"]==n]
                assert len(group)==n*p[mode+"_confirmed"+str(n)]
                assert p[mode+"_confirmed"+str(n)]<=p[mode+"_replay"+str(n)]
                if not group:continue
                assert p[mode+"_observed"]>=n
                assert sorted(x["j"]for x in group)==(list(range(n)) if n==16 else [0,4,8,12])
                for x in group:
                    y=old[visit(x)]
                    assert x["base"]==y["record"] and x["state"]==y["last"]
                    assert x["saved"]==int(bool(y["save"]))
                    for k in ("history","cut","ticks","success","correct"):assert x[k]==y[k]
                    assert all(len(x[k])==64 for k in ("base","current","state","scores","comparison"))
    assert all(key(x)in seen for x in results)
    print("LIFECASE",len(seen),"packages",len(results),"comparisons including pilots")


def reduce_(pairs,k,origin):
    total=right=both=wrong=opposed=refusal=layout=good=lost=0
    words=defaultdict(list)
    groups=defaultdict(list)
    for a,b in pairs:
        y=a["want"]
        assert y==b["want"]
        total+=1
        hit=a[k]==b[k]==y
        old=a[origin]==b[origin]==y
        right+=int(hit)
        layout+=int(a[k]!=b[k])
        words[a["wording"]].append(hit)
        groups[a["panel"],a["group"]].append(hit)
        invalid=lambda x:x[k]!=y and x[k]in (0,1)
        risk=invalid(a)or invalid(b)
        wrong+=int(risk)
        refusal+=int(y==2 and risk)
        opposed+=int(any(invalid(t) and t[k]!=t[origin]for t in (a,b)))
        good+=int(hit and not old)
        lost+=int(old and not hit)
    return dict(layout=layout,n=total,hits=right,wrong=wrong,forbidden=refusal,
                harms=opposed,repaired=good,spoiled=lost,unique=len(words),groups=len(groups),
                distinct=sum(map(all,words.values())),intact=sum(map(all,groups.values())))


def check():
    assert not sys.flags.optimize
    rollout()
    settings={key(p):p for p in records("gatehouse_settings")}
    gates={(key(r),r["arm"]):r for r in records("gatehouse_gate")}
    summaries=records("gatehouse_panel")
    articles={}
    steps=defaultdict(list)
    for f in sorted(ROOT.glob("gatehouse_steps_*.csv")):
        for r in records(f.stem):steps[key(r),r["arm"]].append(r)
    for r in records("gatehouse_fits"):
        tag=key(r)
        a=r["arm"]
        articles[tag,a]=r
        x=steps[tag,a]
        assert r["updates"]==len(x)==(0 if a in ("actual","gru")else 256)
        assert bool(x)==(r["before"]!=r["after"])
        assert all(0<=v["hits"]<=54 and v["step"]==j and v["pieces"]>=54 and
              float(v["loss"])>=0 and float(v["norm"])>=0 for j,v in enumerate(x,1))
    examined=0
    for tag,s in settings.items():
        if not s["available"]:continue
        assert s["steps"]==256 and s["batch"]==54 and s["threshold"]=="0.65"
        assert float(s["drift"])<=1e-5
        panels={r["panel"]for r in summaries if key(r)==tag}
        assert {"fresh","prior","fresh_order","fresh_ordinary","desk"}<=panels
        names=["gatehouse_%s%d_view%d"%(*tag,v)for v in (0,1)]
        pairs=list(zip(*[records(n)for n in names],strict=True))
        assert len(pairs)==548
        for idx,(a,b)in enumerate(pairs):
            for token in ("actor","seed","n","panel","group","want","wording"):assert a[token]==b[token]
            assert key(a)==tag and a["n"]==idx and a["layout"]==0 and b["layout"]==1
            for x in (a,b):
                for arm in ARMS:
                    v=[float(x[arm+str(t)])for t in range(3)]
                    if sum(v):
                        assert abs(sum(v)-1)<1e-6 and min(v)>=0.
                        assert x[arm]==(v.index(max(v))if max(v)>=.65 else 2)
                    else:assert not x["seen"]and x[arm]==-1
        assert sum(v["seen"]for row in pairs for v in row)==s["rendered"]
        table0={}
        for arm in ARMS:
            old="gru"if arm.startswith("g")else "actual"
            assert articles[tag,arm]["before"]==articles[tag,old]["before"]
            for p in panels:
                rows=[z for z in pairs if z[0]["panel"]==p or
                    (p=="fresh"and z[0]["panel"].startswith("fresh_")) or
                    (p=="prior"and z[0]["panel"] not in ("fresh_order","fresh_ordinary","desk"))]
                scores=reduce_(rows,arm,old)
                q,=[x for x in summaries if key(x)==tag and x["arm"]==arm and x["panel"]==p]
                assert all(q[k]==v for k,v in scores.items())
                table0[arm,p]=scores
        for g in ("","g"):
            old="gru" if g else "actual"
            arm=g+"lesson"
            score=gates[tag,arm]
            keep=all((table0[old,q]["hits"]-table0[arm,q]["hits"])*100<=2*table0[arm,q]["n"]
                     for q in panels if q not in ("fresh","fresh_order","fresh_ordinary","desk"))
            f,d,p=[table0[arm,q]for q in ("fresh","desk","prior")]
            assert (f["groups"],d["n"],d["unique"],p["n"])==(32,22,18,430)
            required=dict(complete=f["intact"],wrong=f["wrong"],forbidden=f["forbidden"],
                before=table0[old,"fresh"]["intact"],earlier=table0[old,"desk"]["hits"],
                desk=d["hits"],distinct=d["distinct"],new_risk=p["harms"],preserved=int(keep),
                refresh=table0[g+"refresh","fresh"]["intact"],sham=table0[g+"sham","fresh"]["intact"])
            assert all(score[t]==v for t,v in required.items())
            ok=(s["replay"] and keep and not p["harms"]and d["hits"]>=20 and d["distinct"]>=17
                and f["intact"]>=max(24,required["refresh"],required["sham"]+1)and not f["forbidden"])
            assert score["passed"]==int(ok)
            examined+=1
    assert examined==len(gates)
    print("GATEHOUSE",len(articles),"contact records",examined,"decision rows")
    if (ROOT/"gatehousevisit_summary.csv").is_file():verify("gatehousevisit")


if __name__=="__main__":check()
