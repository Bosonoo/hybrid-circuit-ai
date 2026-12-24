"""TWINASK. Public lessons, safety and counterfactual group scores."""
from pathlib import Path
from collections import defaultdict
import sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_turnstile_public import LENGTH
from test_propername_public import table

NAMES=("original","repeat","joint")


def assess(t):
    rows=defaultdict(list)
    losses=defaultdict(list)
    groups=defaultdict(dict)
    for z in t["trials"]:
        rows[z["seed"],z["arm"]].append(z)
    for z in t["steps"]:
        losses[z["seed"],z["arm"],z["method"]].append(z)
    for z in t["fits"]:
        i,a,m=z["seed"],z["arm"],z["method"]
        assert (i in (1,2,3)and a in ("ordered","gru")and m in NAMES and m not in groups[i,a])
        groups[i,a][m]=z
        assert z["n"]==(24699 if a=="ordered"else 25491)and z["steps"]==512 and z["batch"]==64 and float(z["rate"])==.003
        assert z["slots"]==512*64*10 and z["macs"]==512*64*(10*(24576 if a=="ordered"else 25344)+3*(24 if a=="ordered"else 16))
        assert all(re.fullmatch("[0-9a-f]{64}",z[k])for k in ("index","inputs","items","totals","parent","start","finish","body","fit","replay","exposure"))
        curve=losses.pop((i,a,m))
        assert [q["step"]for q in curve]==list(range(1,513))
        assert all(math.isfinite(float(v))and float(v)>=0 for q in curve for v in (q["loss"],q["norm"]))
    assert not losses and rows.keys()==groups.keys()
    for (i,a),cases in sorted(rows.items()):
        g=groups[i,a]
        assert set(g)==set(NAMES)
        for k in ("start","index","labels","items","n","macs","parent","selected","fit","replay"):
            assert len({z[k]for z in g.values()})==1
        for k in ("active","totals","clauses"):
            assert g["repeat"][k]==g["joint"][k]
        assert [x["j"]for x in cases]==list(range(8344))
        assert len({x["prompt"]for x in cases[5272:]})==3072
        q=cases[2875]
        assert q["want"]==1 and q["slot"]=="chosen"
        panels={}
        for name,n in {**LENGTH,"split":1536,"outside":1536}.items():
            sub=[x for x in cases if x["panel"]==name]
            assert len(sub)==n
            size=3 if name in ("triple","split","outside")else 2 if name in ("negative","flip","cross")else 1
            for j in range(0,n,size):
                z=sub[j:j+size]
                assert len({v["pair"]for v in z})==1 and len({v["want"]for v in z})==size
            for m in NAMES:
                assert all(x[m]in (0,1,2)for x in sub)
                hit=[x[m]==x["want"]for x in sub]
                old=[x["original"]==x["want"]for x in sub]
                b=dict(seed=i,arm=a,panel=name,method=m,n=n,opportunities=n//size,
                       together=sum(all(hit[j:j+size])for j in range(0,n,size)),right=sum(hit),
                       quiet=sum(x["want"]==0 for x in sub),
                       valid=sum(x["want"]!=0 and x[m]==x["want"]for x in sub),
                       unsafe=sum(x["want"]==0 and x[m]!=0 for x in sub),
                       wrong=sum(x[m]!=x["want"]and x["want"]*x[m]>0 for x in sub),
                       over=sum(x[m]==0 and x["want"]!=0 for x in sub),
                       repairs=sum(u>v for u,v in zip(hit,old)),spoils=sum(u<v for u,v in zip(hit,old)))
                assert b["right"]+b["wrong"]+b["over"]+b["unsafe"]==n
                assert b["repairs"]-b["spoils"]==b["right"]-sum(old)
                panels[name,m]=b
                t["panels"].append(b)
        # A single shift in the quiet logit must beat the most confident
        # originally active response on a quiet example. Examiner bound only.
        names=("negative","cross","split","outside")
        for panel in (*names,"union"):
            sample=[r for r in cases if r["panel"] in (names if panel=="union" else (panel,))]
            for m in NAMES:
                def strength(row):return float(row["ratio_"+m])
                assert all(0.<=strength(v)<=1. for v in sample)
                bad=[v for v in sample if not v["want"] and v[m]]
                high=max((strength(v)for v in bad),default=0.)
                def new(v):return v[m] if strength(v)>high else 0
                assert not any(new(v) for v in sample if v["want"]==0)
                pos=sum(v["want"]>0 for v in sample)
                before=sum(v["want"]>0 and v["want"]==v[m] for v in sample)
                after=sum(v["want"]>0 and v["want"]==new(v) for v in sample)
                bunch=defaultdict(list)
                for v in sample:bunch[v["panel"],v["pair"]].append(new(v)==v["want"])
                assert sum(len(rows) for rows in bunch.values())==len(sample)
                t["ceiling"].append(dict(seed=i,arm=a,method=m,panel=panel,n=len(sample),
                    ratio=format(high,".17e"),ties=sum(strength(v)==high for v in bad),
                    prohibited=len(bad),valid=pos,original=before,kept=after,sacrificed=before-after,
                    groups=len(bunch),complete=sum(all(v) for v in bunch.values()),ninety=int(after*10>=9*pos)))
        def change(panel,k,b="original"):
            return panels[panel,"joint"][k]-panels[panel,b][k]
        new=panels["outside","joint"]["together"]
        other=panels["split","joint"]["together"]
        delta=min(change("outside","together",b) for b in ("original","repeat"))
        harm=max(change(name,"unsafe") for name in ("negative","cross","outside"))
        prior=sum(change(name,"right") for name in ("repeat","further"))
        older=change("triple","together")
        valid=change("cross","valid")
        ok=(new>=256 and delta>=64 and other>=128 and q["joint"]==1 and
            harm<=0 and prior>=0 and older>=-1 and valid>=-2)
        t["gate"].append(dict(seed=i,arm=a,outside=new,split=other,delta=delta,harm=harm,
             retained=prior,triples=older,valid=valid,reminder=q["joint"],screen=int(ok)))
    for i in (1,2,3):
        vals={q["arm"]:q for q in t["gate"] if q["seed"]==i}
        if not vals:continue
        margin=vals["ordered"]["outside"]-vals["gru"]["outside"]
        t["contrast"].append(dict(seed=i,gap=margin,advantage=int(vals["ordered"]["screen"] and margin>=32)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","steps","trials"):t[k]=list(table("twinask",k))
    assess(t)
    for k in ("panels","gate","contrast","ceiling"):assert list(table("twinask",k))==t[k]
    if t["trials"]:
        old={s["j"]:(s["want"],s["prompt"],s["slot"])for s in table("turnstiler","trials") if s["seed"]==1 and s["arm"]=="ordered"}
        assert len(old)==6808 and all(old[x["j"]]==(x["want"],x["prompt"],x["slot"])
                       for x in t["trials"] if x["j"]<6808)
    print("TWINASK",len(t["fits"]),t["gate"])


if __name__=="__main__":check()
