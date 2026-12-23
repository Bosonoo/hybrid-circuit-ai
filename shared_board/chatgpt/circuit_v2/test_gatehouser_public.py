"""Recompute GATEHOUSER per history including new active decisions on old requests."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_gatehouse_public import records,key,reduce_,ROOT

ARMS="actual refresh lesson sham gru grefresh glesson gsham anchor other ganchor gother".split()


def check():
    assert not sys.flags.optimize
    settings={key(p):p for p in records("gatehouser_settings")}
    gates={(key(r),r["arm"]):r for r in records("gatehouser_gate")}
    summaries=records("gatehouser_panel")
    articles={}
    steps=defaultdict(list)
    for f in sorted(ROOT.glob("gatehouser_steps_*.csv")):
        for r in records(f.stem):steps[key(r),r["arm"]].append(r)
    for r in records("gatehouser_fits"):
        tag=key(r)
        a=r["arm"]
        assert (tag,a) not in articles
        articles[tag,a]=r
        x=steps[tag,a]
        assert r["updates"]==len(x)==(0 if a in ("actual","gru")else 256)
        assert bool(x)==(r["before"]!=r["after"])
        assert all(0<=v["hits"]<=54 and v["step"]==j and v["pieces"]>=54 and
              float(v["loss"])>=0 and float(v["norm"])>=0 for j,v in enumerate(x,1))
        for row in x:
            assert abs(float(row["loss"])-float(row["original"])-4*float(row["divergence"]))<1.e-7
            assert float(row["divergence"])>=-1.e-10
    examined=0
    for tag,s in settings.items():
        if not s["available"]:continue
        assert s["steps"]==256 and s["batch"]==54 and s["threshold"]=="0.65"
        assert float(s["drift"])<=1e-5
        panels={r["panel"]for r in summaries if key(r)==tag}
        assert {"fresh","prior","fresh_order","fresh_ordinary","desk"}<=panels
        names=["gatehouser_%s%d_view%d"%(*tag,v)for v in (0,1)]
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
            arm=g+"anchor"
            score=gates[tag,arm]
            keep=all((table0[old,q]["hits"]-table0[arm,q]["hits"])*100<=2*table0[arm,q]["n"]
                     for q in panels if q not in ("fresh","fresh_order","fresh_ordinary","desk"))
            f,d,p=[table0[arm,q]for q in ("fresh","desk","prior")]
            assert (f["groups"],d["n"],d["unique"],p["n"])==(32,22,18,430)
            required=dict(mixed=table0[g+"lesson","fresh"]["intact"],
                mixed_risk=table0[g+"lesson","prior"]["harms"],other_risk=table0[g+"other","prior"]["harms"],
                complete=f["intact"],wrong=f["wrong"],forbidden=f["forbidden"],
                before=table0[old,"fresh"]["intact"],earlier=table0[old,"desk"]["hits"],
                desk=d["hits"],distinct=d["distinct"],new_risk=p["harms"],preserved=int(keep),
                refresh=table0[g+"refresh","fresh"]["intact"],sham=table0[g+"sham","fresh"]["intact"])
            assert all(score[t]==v for t,v in required.items())
            ok=(s["replay"] and keep and not p["harms"]and d["hits"]>=20 and d["distinct"]>=17
                and f["intact"]>=max(24,required["refresh"],required["sham"]+1)and not f["forbidden"])
            ok=ok and f["intact"]>=required["mixed"] and p["harms"]<min(required["mixed_risk"],required["other_risk"])
            assert score["passed"]==int(ok)
            examined+=1
    assert examined==len(gates)
    print("GATEHOUSER",len(articles),"contact records",examined,"decision rows")


if __name__=="__main__":check()
