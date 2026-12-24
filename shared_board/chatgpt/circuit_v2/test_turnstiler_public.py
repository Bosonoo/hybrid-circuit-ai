"""TURNSTILER. Independent public recount linked to original TURNSTILE."""
from pathlib import Path
from collections import defaultdict
import sys,re,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_turnstile_public import LENGTH
from test_propername_public import table

NAMES=("old","sum","sign","four","spread")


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
        assert all(re.fullmatch("[0-9a-f]{64}",z[k])for k in ("index","inputs","items","base","parent","start","finish","body","fit","replay","exposure"))
        curve=losses.pop((i,a,m))
        assert [q["step"]for q in curve]==list(range(1,513))
        assert all(math.isfinite(float(v))and float(v)>=0 for q in curve for v in (q["loss"],q["norm"]))
    assert not losses and rows.keys()==groups.keys()
    for (i,a),cases in sorted(rows.items()):
        g=groups[i,a]
        assert set(g)==set(NAMES) and g["old"]["base"]==g["old"]["finish"]
        for k in ("start","index","labels","items","practice","n","macs","terms","unseen","parent","trained","tested"):
            assert len({z[k]for z in g.values()})==1
        assert [x["j"]for x in cases]==list(range(6808))
        assert len({x["prompt"]for x in cases[5272:]})==1536
        q=cases[2875]
        assert q["want"]==1 and q["slot"]=="chosen"
        panels={}
        for name,n in {**LENGTH,"split":1536}.items():
            sub=[x for x in cases if x["panel"]==name]
            assert len(sub)==n
            size=3 if name in ("triple","split")else 2 if name in ("negative","flip","cross")else 1
            for j in range(0,n,size):
                z=sub[j:j+size]
                assert len({v["pair"]for v in z})==1 and len({v["want"]for v in z})==size
            for m in NAMES:
                assert all(x[m]in (0,1,2)for x in sub)
                hit=[x[m]==x["want"]for x in sub]
                old=[x["old"]==x["want"]for x in sub]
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
        def change(p,key,base="old"):
            return panels[p,"spread"][key]-panels[p,base][key]
        earlier={k:sum(change(p,k)for p in ("repeat","further"))for k in ("unsafe","wrong","over")}
        novel=change("split","together")
        margin=min(change("split","together",m)for m in ("sum","sign","four"))
        spared=-change("cross","unsafe")
        quiet=-change("split","unsafe")
        valid=change("cross","valid")
        triples=change("triple","together")
        ok=novel>=16 and margin>=8 and quiet>=0 and spared>=10 and valid>=-2 and triples>=-1 and q["spread"]==1 and max(earlier.values())<=0
        t["gate"].append(dict(seed=i,arm=a,novel=novel,margin=margin,saved=quiet,spared=spared,valid=valid,
                         triples=triples,reminder=q["spread"],**earlier,screen=int(ok)))


def check():
    assert not sys.flags.optimize
    read=lambda k:list(table("turnstiler",k))
    t=defaultdict(list)
    for k in ("fits","steps","trials"):t[k]=read(k)
    assess(t)
    for k in ("panels","gate"):assert read(k)==t[k]
    if t["trials"]:
        history={(x["seed"],x["kind"],x["j"]):x for x in table("turnstile","items")if x["model"]=="mandater"}
        for z in t["trials"]:
            if z["j"]>=5272:continue
            x=history[z["seed"],"rc"if z["arm"]=="ordered"else"gru",z["j"]]
            assert x["prompt"]==z["prompt"]and x["original"]==z["old"]and x["want"]==z["want"]
    print("TURNSTILER",len(t["fits"]),len(t["trials"]),t["gate"])


if __name__=="__main__":check()
