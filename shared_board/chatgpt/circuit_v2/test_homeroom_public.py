"""Replay public HOMEROOM thresholds from receipts, choices and counts. No PyTorch."""
import csv,math,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import homeroom_scores as g


def table(name):
    for path in sorted((g.Path(__file__).parent/"metrics").glob("homeroom_"+name+"_???.csv")):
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
        assert fit["size"]==52464160 and fit["state"]==28197 and fit["steps"]==32000
        assert fit["restored"]==10 and fit["active"]==(4097280 if a in ("tail","baretail")else fit["size"])
        assert (fit["alpha"],fit["beta"])==dict(matrix=(2,0),nodecay=(0,0)).get(a,(2,2))
        if a not in ("fresh","baretail"):assert fit["parent"]==g.p.PARENTS[i-1]
        raw=[x for x in traces if key(x)==(a,i)]
        assert [x["step"]for x in raw]==list(range(0,32001,25))
        assert all(math.isfinite(x["monitor_loss"]) and 0<=x["practice"]<=300 and 0<=x["monitor"]<=115 for x in raw)
        sn=[x for x in backups if key(x)==(a,i)]
        assert [x["step"]for x in sn]==list(g.p.SAVES) and sn[-1]["model"]==fit["whole"]
        assert a in g.p.ALLOW and fit["rate_end"]==.0003*.05 and fit["extra"]==52464160*4
        assert fit["center"]==int(a in ("home","together")) and fit["rehearse"]==.2*int(a in ("review","together"))
        assert fit["examples"]==64000 and fit["labels"]>=64000
        assert (fit["histories"],fit["supervision"])==g.p.REVIEW[i-1]
        for x in raw[1:]:
            j=x["step"]
            assert x["reviews"]==j//8-(j-25)//8
            rate=.0003*(.05+.95*.5*(1+math.cos(math.pi*max(0.,(j-20000)/12000))))
            assert abs(x["eta"]-rate)<1.e-12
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
            assert w["integrated"]==int(a not in ("fresh","baretail","shuffle")and results[a,i]["delayed"]and won and hold)
            exact=next(x["complete"] for x in tests if key(x)==(a,i) and x["form"]==0)
            marks=g.mark(w,results[a,i],exact,base["visit_complete"])
            assert all(w[k]==v for k,v in marks.items())
    assert list(g.contrasts(writers))==list(table("factors"))
    print("HOMEROOM",len(fits),"fits",len(writers),"tested writers including three references",sum(w["joint_writing"]for w in writers),"passing all criteria")


if __name__=="__main__":check()
