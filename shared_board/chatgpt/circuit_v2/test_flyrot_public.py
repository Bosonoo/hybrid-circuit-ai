"""Check FLYROT identity changes and flips from the archived trials."""
import sys,math,re
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_flyfold_public import answer,table

ARMS=("local","slots","hybrid","islands","tied")
PANELS={"transfer":128,"fresh":32,"double":32}
ROUTES=("ordinary","round","one","two","coherent")


def assess(t):
    ref={(r["seed"],r["arm"]):r for r in table("flyfold","fits")}
    base={(r["seed"],r["arm"],r["panel"]):r for r in table("flyfold","outputs")}
    words=defaultdict(str)
    for v in table("flyfold","events"):
        k=v["panel"]
        if k in PANELS and v["j"]<2*PANELS[k]:
            events=[int(x) for x in v["changes"][1:].split("_")]
            words[k]+="".join(str(answer(j,events))for j in range(6))
    rows=defaultdict(list)
    fits={}
    for q in t["runs"]:
        i,a=q["seed"],q["arm"]
        assert a in ARMS and (i,a)not in fits
        assert all(ref[i,a][x]==q[y]for x,y in
              (("weights","file"),("last","model"),("fit","epoch"),("replay","replayed")))
        assert all(re.fullmatch("[0-9a-f]{64}",q[x])for x in ("exam","replay","script"))
        fits[i,a]=q
    for r in t["groups"]:
        k=(r["seed"],r["arm"],r["panel"],r["route"])
        assert k[:2]in fits and r["j"]==len(rows[k])
        rows[k].append(r)
    runs={}
    for r in t["rolls"]:
        k=(r["seed"],r["arm"],r["panel"],r["route"])
        assert k[:2]in fits and k not in runs
        assert all(re.fullmatch("[0-9a-f]{64}",r[x])for x in ("data","trace","labels"))
        assert math.isfinite(float(r["seconds"])+float(r["again"]))
        runs[k]=r
    for i in sorted(set(j for j,_ in fits)):
        scores={}
        for a in ARMS:
            assert (i,a)in fits
            for panel,size in PANELS.items():
                src=(i,a,panel)
                goal=words[panel]
                original="".join(str("abcdefx".index(z))for z in base[src]["answers"][:size*12])
                assert len(original)==len(goal)==size*12
                expected=sum(original[j:j+12]==goal[j:j+12]for j in range(0,len(goal),12))
                for route in ROUTES:
                    key=(*src,route)
                    z=runs.pop(key)
                    assert z["ticks"]==base[src]["ticks"]
                    cases=rows.pop(key)
                    assert len(cases)==size
                    now=first=direct=switched=repair=spoil=different=unclear=0
                    values=[]
                    leads=[]
                    for j,r in enumerate(cases):
                        pred=r["output"][1:]
                        assert len(pred)==12 and set(pred)<=set("0123456")and r["output"][0]=="n"
                        gold=goal[12*j:12*j+12]
                        was=original[12*j:12*j+12]
                        now+=pred==gold
                        switched+=was!=pred
                        for t0,b,y in zip(gold,was,pred,strict=True):
                            direct+=t0==y
                            different+=b!=y
                            repair+=t0==y and t0!=b
                            spoil+=t0!=y and t0==b
                            unclear+=y=="6"
                        n=[int(q)for q in r["times"].split("|")]
                        assert len(n)==12 and all(0<=v<=z["ticks"]for v in n)
                        first+=sum(v<z["ticks"]for v in n)
                        gap=[float(q)for q in r["gap"].split("|")]
                        lead=[float(q)for q in r["lead"].split("|")]
                        assert len(gap)==len(lead)==12 and all(map(math.isfinite,gap+lead))
                        for t0,y,f,g in zip(gold,pred,gap,lead,strict=True):
                            assert (g<=1.e-6)==(y=="6") and (f>1.e-6)==(y==t0)
                        values.extend(gap)
                        leads.extend(lead)
                    if route=="ordinary":assert not(different or first)and now==expected
                    assert direct==sum(a==b for a,b in zip(original,goal))+repair-spoil
                    row=dict(seed=i,arm=a,panel=panel,route=route,n=size*12,right=direct,
                           unsteady=first,flips=different,repairs=repair,spoiled=spoil,
                           other=different-repair-spoil,ties=unclear,groups=size,complete=now,
                           changed=switched,delta=now-expected,mean_gap=round(math.fsum(values)/len(goal)*1000000),
                           mean_lead=round(math.fsum(leads)/len(goal)*1000000))
                    t["panels"].append(row)
                    scores[a,panel,route]=row
        for route in ("one","two"):
            x=scores["local","fresh",route]
            y=scores["slots","fresh",route]
            z=max(scores["local","fresh",r]["flips"]for r in ("round","coherent"))
            n=x["n"]
            effect=(x["flips"]*100>=5*n and (x["flips"]-z)*100>=4*n and z*100<=n)
            short=scores["local","transfer",route]
            t["decision"].append(dict(seed=i,route=route,n=n,local=x["flips"],control=z,
                 simple=y["flips"],attributed=int(effect),better=int((x["flips"]-y["flips"])*100>=3*n),
                 old=short["complete"],useful=int(short["complete"]>=96 and short["delta"]>=-2)))
    assert not rows and not runs


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","rolls","groups"):t[k]=list(table("flyrot",k))
    assess(t)
    for k in ("panels","decision"):assert t[k]==list(table("flyrot",k))
    print("FLYROT",len(t["groups"]),t["decision"])


if __name__=="__main__":check()
