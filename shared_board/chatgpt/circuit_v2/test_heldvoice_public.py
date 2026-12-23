"""Public checks for paired evidence, interruption, silence and story outcomes."""
from pathlib import Path
from collections import defaultdict
import csv
import sys


def rows(t):
    m=Path(__file__).resolve().parent/"metrics"
    return [r for f in sorted(m.glob("heldvoice_"+t+"_*.csv"))for r in csv.DictReader(f.open(encoding="utf8"))]


def key(x):return x["actor"],x["seed"]


def verify():
    fits=rows("fit")
    trials=rows("rows")
    paths=rows("receipts")
    checks=rows("history")
    current=rows("uninterrupted")
    choice=rows("decision")
    stats=rows("panels")
    assert fits and len(fits)==len(set(map(key,fits)))
    assert len(trials)==3072*len(fits) and len(paths)==256*len(fits)
    assert len(checks)==384*len(fits)and len(current)==96*len(fits)
    assert len(choice)==2*len(fits)and len(stats)==16*len(fits)
    arms="naked first last continuous plan erase donor teacher".split()
    for fit in fits:
        mine=lambda seq:[r for r in seq if key(r)==key(fit)]
        assert int(fit["extra"])==979 and int(fit["ticks"])>0
        assert all(len(fit[c])==64 for c in ("origin","permission","file","again","author","op","current"))
        assert all(int(t["j"])%2 for t in mine(current))
        records={(x["form"],x["d"],x["kind"],x["arm"]):x for x in mine(paths)}
        assert len(records)==256
        for (f,d,k,a),data in records.items():
            assert data["initial"]==records[f,d,k,"plan"]["initial"]
            if a=="donor":assert data["plan"]==records[f,str(int(d)^1),k,"plan"]["plan"]
        history={(x["form"],x["j"],x["d"],x["kind"]):x for x in mine(checks)}
        assert len(history)==384
        for h in history.values():
            rate=0
            for j in range(4):
                keep,take,clear=(float(h[y+str(j)])for y in "hac")
                assert min(keep,take,clear)>=0 and abs(keep+take+clear-1)<1.e-6
                rate=rate*keep+take
            assert abs(rate-float(h["live"]))<1.e-6
        computed=defaultdict(dict)
        for z in mine(trials):
            f,j,d,k,a=map(z.get,("form","j","d","kind","arm"))
            assert a in arms
            computed[f,a][j,d,k]=z
            assert z["aside"]==history[f,j,d,k]["aside"]
            t=lambda s:int(z[s])
            assert t("open")==t("structure")*t("role")*t("tool")*t("signal")
            assert t("complete")==t("open")*t("right")
            grade=t("complete") if k!="3" else t("quiet")*t("proposed_rest")
            assert grade==t("request") and grade*t("aside")==t("whole")
            assert (t("quiet")==1)==(t("pieces")==1 and t("ended")==1)
        for form in ("common","novel"):
            values={}
            for a in arms:
                [panel]=[p for p in mine(stats)if p["arm"]==a and p["form"]==form]
                series=computed[form,a]
                assert len(series)==192
                acts=[(k,r)for k,r in series.items()if k[2]!="3"]
                use=[r for k,r in acts if k[2]!="0"]
                assert len(acts)==144 and len(use)==96
                total=lambda name:sum(int(r[name])for k,r in acts)
                score={k:total(k) for k in ("complete","open","structure","role","tool","right","signal",
                                            "masked","lines","copied","words","ended","rival_action")}
                score["donor"]=sum(int(r["rival_action"])for k,r in acts if r["edit"]=="1")
                assert sum(r["edit"]=="1"for k,r in acts)==72
                score["stopped"]=sum(int(r["request"])for k,r in series.items()if k[2]=="3")
                score["lost"]=sum(r["complete"]<computed[form,"first"][k]["complete"] for k,r in acts if k[2]!="0")
                for j,name in enumerate(("revision","possible","elsewhere")):
                    score[name]=sum(int(r["complete"])for k,r in acts if int(k[2])==j)
                groups={(j,d)for j,d,k in series}
                assert len(groups)==48
                score["groups"]=sum(all(int(series[j,d,k]["whole"])for k in "0123")for j,d in groups)
                assert all(int(panel[k])==v for k,v in score.items())
                values[a]=score
            [q]=[x for x in mine(choice)if x["form"]==form]
            p=values["plan"]
            delta=p["complete"]-values["continuous"]["complete"]
            shift=values["donor"]["donor"]-p["donor"]
            assert int(q["exchanged"])==shift and int(q["benefit"])==delta
            good=min(p["revision"],p["possible"],p["elsewhere"])>=36 and p["stopped"]==48
            good&=p["groups"]>=32 and p["lost"]<=2
            assert int(q["behaviour"])==good
            assert int(q["passed"])==int(good and delta>=8 and shift>=12)
    print("HELDVOICE",len(fits),"fits",len(checks),"visits",sum(int(q["passed"])for q in choice),"passing panels")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    verify()
