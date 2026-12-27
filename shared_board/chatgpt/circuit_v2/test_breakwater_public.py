"""Replay public BREAKWATER thresholds from receipts, choices and counts. No PyTorch."""
import csv,math,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import breakwater_scores as g


def table(name):
    for path in sorted((g.Path(__file__).parent/"metrics").glob("breakwater_"+name+"_???.csv")):
        with path.open(encoding="utf-8")as fh:
            for row in csv.DictReader(fh):
                out={}
                for k,v in row.items():
                    if v.lstrip('-').isdigit() and len(v)<18:out[k]=int(v)
                    elif len(v)==64 or not v:out[k]=v
                    else:
                        try:out[k]=float(v)
                        except ValueError:out[k]=v
                yield out


def check():
    key=lambda r:(r["arm"],r["seed"])
    writers=list(table("writers"))
    bench={key(z):z for z in writers}
    assert len(bench)==len(writers) and set(i for a,i in bench if a=="baseline")=={1,2,3}
    fits={key(q):q for q in table("fits")}
    results={key(q):q for q in table("change")}
    traces=list(table("course"))
    cases=list(table("items"))
    tests=list(table("wording"))
    backups=list(table("backups"))
    for (a,i),fit in fits.items():
        assert fit["size"]==52464160 and fit["state"]==28197 and fit["steps"]==48000
        assert a in g.p.ALLOW and fit["restored"]==10 and fit["active"]==fit["size"]
        assert (fit["alpha"],fit["beta"])==(2,2) and fit["parent"]==g.p.PARENTS[i-1]
        raw=[x for x in traces if key(x)==(a,i)]
        assert [x["step"]for x in raw]==list(range(0,48001,25))
        for x in raw:
            lim,eta=g.p.schedule(a,max(1,x["step"]))
            assert x["limit"]==lim and abs(x["rate"]-eta)<1e-12
        for (b,j),matched in fits.items():
            if i!=j or a>=b:continue
            last=32000 if (a in ("even","settle"))==(b in ("even","settle"))else 8000
            for q in ("parent","drive","goals"):assert fit[q]==matched[q]
            other=[x for x in traces if key(x)==(b,j)]
            for x,y in zip(raw[:1+last//25],other[:1+last//25],strict=True):
                assert {k:v for k,v in x.items()if k!="arm"}=={k:v for k,v in y.items()if k!="arm"}
            left,=[x for x in backups if key(x)==(a,i) and x["step"]==last]
            right,=[x for x in backups if key(x)==(b,j) and x["step"]==last]
            assert all(left[k]==right[k] for k in ("series","model","proof","moments"))
        assert all(math.isfinite(x["monitor_loss"]) and 0<=x["practice"]<=300 and 0<=x["monitor"]<=115 for x in raw)
        sn=[x for x in backups if key(x)==(a,i)]
        assert [x["step"]for x in sn]==list(g.p.SAVES) and sn[-1]["model"]==fit["whole"]
        if (a,i)in results:
            forms=sorted([x for x in tests if key(x)==(a,i)],key=lambda x:x["form"])
            assert [z["form"]for z in forms]==list(range(4))
            z=g.c.c.measure(raw,forms[0]["raw"])
            assert results[a,i]==dict(arm=a,seed=i,**z,**g.c.c.stability(raw,z)) and bench[a,i]["whole"]==fit["whole"]
    assert len(cases)==24*len(writers)
    for (a,i),w in bench.items():
        these=sorted([x for x in cases if key(x)==(a,i)],key=lambda x:(x["swap"],x["j"]))
        assert [(x["swap"],x["j"])for x in these]==[(s,j) for s in range(2)for j in range(12)]
        marks=dict(**g.face(these),**g.grade(these))
        assert all(w[k]==q for k,q in marks.items())
        assert w["visit_visits"]==192 and w["visit_attempts"]==384
        base=bench["baseline",i]
        hold=(w["visit_complete"]>=base["visit_complete"]-3 and w["visit_unwanted"]<=base["visit_unwanted"]and
              w["unsolicited"]<=base["unsolicited"] and all(w[n]>=base[n]for n in base if n.startswith("prior_")))
        won=marks["form_cause"]>=base["form_cause"]+3 and marks["both"]>=base["both"]+2
        assert w['creative_gain']==int(won)and w['held']==int(hold)
        if a=="baseline":assert w["whole"]==g.p.PARENTS[i-1]
        else:
            assert w["integrated"]==int(results[a,i]["delayed"]and won and hold)
    print("BREAKWATER",len(fits),"fits",len(writers),"tested writers including three references",sum(w["integrated"]for w in writers),"passing all criteria")


if __name__=="__main__":check()
