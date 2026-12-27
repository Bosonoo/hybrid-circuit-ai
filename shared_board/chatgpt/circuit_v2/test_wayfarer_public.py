"""Replay public WAYFARER thresholds from receipts, choices and counts. No PyTorch."""
import csv,math,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wayfarer_scores as g


def table(name):
    for path in sorted((g.Path(__file__).parent/"metrics").glob("wayfarer_"+name+"_???.csv")):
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
    links=list(table("links"))
    paired=list(table("pairs"))
    choices=list(table("responses"))
    summaries=list(table("linked"))
    conclusions=list(table("conclusions"))
    assert len(conclusions)==len(results)==len(writers)-3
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
        assert fit["center"]==0 and fit["rehearse"]==(.50 if a in ("anchor","combined") else .05)
        assert fit["examples"]==256000 and fit["labels"]>=256000
        assert (fit["histories"],fit["supervision"])==g.p.REVIEW[i-1]
        for x in raw[1:]:
            j=x["step"]
            assert x["reviews"]==j//2-(j-25)//2
            rate=.0003*(.05+.95*.5*(1+math.cos(math.pi*max(0.,(j-20000)/12000))))
            assert abs(x["eta"]-rate)<1.e-12
        if (a,i)in results:
            forms=sorted([x for x in tests if key(x)==(a,i)],key=lambda x:x["form"])
            assert [z["form"]for z in forms]==list(range(9))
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
            def get(seq):return [t for t in seq if key(t)==(a,i)]
            form=sorted(get(tests),key=lambda x:x["form"])
            pair=sorted(get(paired),key=lambda x:x["form"])
            matrix=[]
            assert len(pair)==9 and len(get(choices))==9*114
            for j,q in enumerate(form):
                subset=sorted([v for v in get(choices)if v["form"]==j],key=lambda z:z["j"])
                assert [r["j"]for r in subset]==list(range(114))
                for f in ("raw","chosen","ended","complete","premature","raw_ties","ties"):
                    assert q[f]==sum(v[f] for v in subset)
                v=[r["complete"]for r in subset]
                matrix.append(v)
                assert q["complete"]==pair[j]["correct"]
                for flag in ("repair","spoil"):
                    up,down=(v,matrix[0]) if flag=="repair"else(matrix[0],v)
                    assert sum(x*(1-y) for x,y in zip(up,down,strict=True))==pair[j][flag]
            assert all(z["intersection"]==sum(all(t)for t in zip(*matrix,strict=True))for z in pair)
            cross=g.connected(get(links))
            assert get(summaries)==[dict(arm=a,seed=i,**v)for v in cross]
            one,=[v for v in cross if v["part"]==2 and v["lead"]=="self"]
            decision=g.gate(results[a,i],w,form[0]["complete"],[v["complete"]for v in form[1:]],one)
            assert get(conclusions)==[dict(seed=i,arm=a,**decision)]
            assert decision["integrated"]==w["integrated"]
            exact=next(x["complete"] for x in tests if key(x)==(a,i) and x["form"]==0)
            marks=g.mark(w,results[a,i],exact,base["visit_complete"])
            assert all(w[k]==v for k,v in marks.items())
    assert list(g.contrast(conclusions))==list(table("factors"))
    print("WAYFARER",len(fits),"fits",len(writers),"tested writers including three references",sum(w["integrated"]for w in writers),"passing all criteria")


if __name__=="__main__":check()
