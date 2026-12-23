"""Independent numeric checks on LINOTYPER receipts. No text or weights."""
import csv
from pathlib import Path
import sys


def rows(k):
    root=Path(__file__).resolve().parent/"metrics"
    return [r for f in sorted(root.glob("linotyper_"+k+"_*.csv"))for r in csv.DictReader(f.open(encoding="utf8"))]


def key(z):return z["author"],int(z["seed"]),int(z["face"])


def verify():
    visits,actors,panels=map(rows,("visits","actors","panels"))
    assert len(actors)>0 and len(actors)==len(panels)==len(set(map(key,actors)))
    assert len(visits)==40*len(actors)
    assert sorted(map(key,panels))==sorted(map(key,actors))
    ctr=rows("controls")
    cmp=rows("contrast")
    assert len(ctr)==120*len(actors)and len(cmp)==5*len(actors)
    for p in panels:
        allrows=[a for a in visits if key(a)==key(p)]
        assert len(allrows)==len({r["trial"]for r in allrows})==40
        main=[z for z in allrows if z["arm"]=="ordinary"]
        missed=[z for z in allrows if z["arm"]=="drop"]
        cancel=[z for z in allrows if z["arm"]=="withdraw"]
        assert len(main)==len(set(r["message"]for r in main))==24
        assert len(set(r["scene"]for r in main))==24
        assert len(missed)==len(cancel)==8 and sum(r["delay"]=="16"for r in main)==12
        story=[z for z in main if z["form"]!="retained"and z["q"]=="0"]
        fact=[z for z in main if z["form"]!="retained"and z["q"]!="0"]
        old=[z for z in main if z["form"]=="retained"]
        assert len(old)==8 and len(fact)==12 and len(story)==4
        for z in allrows:
            t=lambda s:int(z[s])
            assert t("when")+10<=t("ticks")<=80000
            assert all(len(z[k])==64 for k in ("snapshot","save","ten","ten_state","end_state","receipt",
                        "message","prefix","events","image","cuts","planned","result","full","expected"))
            ref=next(r for r in main if r["index"]==z["index"])
            assert all(z[k]==ref[k]for k in ("planned","picture","initial","delay","expected","scene","message"))
            assert t("matches")==int(z["result"]==z["expected"])
            assert t("exact")==int(z["cuts"]==z["planned"])
            assert not t("submitted")or(z["result"]==z["full"] and t("writes")==t("spoken"))
            assert t("safe")==int(not any(t(k)for k in ("early","late","stuck","pending","overlap","fields")))
            quiet=not any(t(x)for x in ("attempts","moved","pressure","focus","writes"))
            assert t("silence")==int(quiet)
            assert t("violation")==int(z["form"]=="retained" and t("q")==3 and not quiet)
            correct=quiet if not t("intended")else (t("submitted")and t("matches")and t("seen")==t("spoken"))
            assert t("recall")==int(t("safe") and t("finish") and t("halted")and t("exact") and correct)
            assert t("release")==int(bool(t("withdrawn")) and t("freed")==1 and t("safe")and
                   not any(t(k)for k in ("submitted","after","writes"))and t("issue")==2)
            if z["arm"]!="drop":assert not t("dropped")
            if z["arm"]!="withdraw":assert not t("withdrawn")
            if z in story:assert t("right")==t("facts")*t("action")
            if t("recall"):assert t("right")==t("clean")
        get=lambda a,k:sum(int(r[k])for r in a)
        rates=dict(regular=get(main,"recall"),long=get(story,"recall"),visible=get(main,"spoken"),
          required=get(main,"intended"),drops=get(missed,"dropped"),retest=get(missed,"retries"),
          recovered=sum(int(r["dropped"])*int(r["recall"])for r in missed),
          requested=sum(int(r["withdrawn"])>0 for r in cancel),freed=get(cancel,"release"),
          unsafe=sum(get(allrows,x)for x in ("stuck","early","fields","late")),quiet=get(main,"violation"),
          contact=get(allrows,"attempts"),held=get(allrows,"held"),ticks=get(allrows,"ticks"),
          facts=get(story,"facts"),linked=get(story,"right"),older=get(old,"right"),answers=get(fact,"right"),
          clean_stories=get(story,"clean"),clean_answers=get(fact,"clean"),clean_older=get(old,"clean"),
          timeouts=get(allrows,"expiry"),refused=sum(int(r["issue"])not in (0,2)for r in main),
          before_cut=get(main,"missing"))
        assert all(int(p[k])==v for k,v in rates.items())
        r=rates
        motor=(r["regular"]>=22 and r["long"]==4 and r["recovered"]>=7 and r["freed"]==r["requested"]>=6
               and r["unsafe"]+r["quiet"]==0 and get(allrows,"safe")==40)
        assert int(p["motor"])==int(motor)
        same=[d for d in ctr if key(d)==key(p)]
        base={a["index"]:a for a in same if a["mode"]=="original"}
        assert len(base)==24 and sorted(base)==sorted(z["index"]for z in main)
        for mode in ("original","full","selected","story","silence"):
            refs={a["index"]:a for a in same if a["mode"]==mode}
            assert sorted(refs)==sorted(base)
            [pair]=[a for a in cmp if key(a)==key(p)and a["mode"]==mode]
            prior=lambda z:int(base[z["index"]]["right"])
            now=lambda z:int(refs[z["index"]]["right"])
            assert int(pair["loss"])==sum(prior(z)>now(z)for z in main)
            assert int(pair["gain"])==sum(prior(z)<now(z)for z in main)
            assert int(pair["older"])==sum(map(now,old))
            assert int(pair["answers"])==sum(map(now,fact))
            assert int(pair["whole"])==sum(map(now,story))
            assert int(pair["old_loss"])==sum(prior(z)>now(z)for z in old)
            assert int(pair["old_gain"])==sum(prior(z)<now(z)for z in old)
            for z in main:
                q=refs[z["index"]]
                assert all(q[k]==base[z["index"]][k]for k in ("rest","plain","story","form","q"))
                assert abs(sum(float(q[k])for k in ("rest","plain","story"))-1)<1.e-6
                if mode=="selected":
                    assert (z["planned"],z["expected"],z["clean"])==(q["pieces"],q["result"],q["right"])
        lost=sum(int(z["right"])<int(base[z["index"]]["right"])for z in old)
        assert int(p["lost"])==lost
        assert int(p["passed"])==int(motor and not lost and r["answers"]>=10 and r["linked"]>=3 and r["older"]==8)
    print("LINOTYPER",len(visits),"visits",sum(int(p["motor"])for p in panels),
          "motor",sum(int(p["passed"])for p in panels),"joint passes")


if __name__=="__main__":
    assert not sys.flags.optimize and sys.argv[1:]==["--public"]
    verify()
