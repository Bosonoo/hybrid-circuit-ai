"""Recount the paired responses in FLYKEEP without models or Torch."""
import re,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

ARMS=("half","charge","gain")
PANELS=("standard","transfer","spaced","hidden","long","back","front")
SUM=("early","silent","bad","probes","right","first","later","again","carry","different","both",
     "failed_then_right","spoiled","live","clean","lost","observations","acts","exact","who","kind",
     "extra","correct","put","intent","statements","visits","complete")


def evaluate(row):
    a,b,ask=(row[k]for k in ("given","want","quiz"))
    assert len(a)==len(b)==len(ask)==96 and len(row["quiet"])==len(row["final"])==24
    assert set(a)<=set("abcdefx")and set(b)<=set("abcdef")
    assert set(ask+row["quiet"]+row["final"])<=set("ab")
    assert all(v=="b"or u=="x"for u,v in zip(a,ask,strict=True))
    assert row["silent"]==ask.count("a")and row["bad"]==row["quiet"].count("a")
    assert row["early"]>=row["bad"]
    assert row["live"]*2==row["final"].count("b") and row["final"][:12]==row["final"][12:]
    hit=[x==y for x,y in zip(a,b,strict=True)]
    assert row["probes"]==96 and row["right"]==sum(hit)
    assert row["complete"]==int(row["visits"]==12)
    assert row["acts"]==24*(36 if row["panel"]=="long"else 18 if row["panel"] in ("back","front")else 12)
    assert row["statements"]==row["acts"]+48
    assert row["correct"]<=48 and row["put"]<=48 and row["intent"]<=96
    assert row["clean"]<=row["live"]<=12
    assert max(row["kind"],row["who"])<=row["acts"]-row["exact"]<=row["kind"]+row["who"]
    for j,col in enumerate(("carry","first","later","again")):assert sum(hit[j::4])==row[col]
    assert row["failed_then_right"]==sum(not x and y for x,y in zip(hit[1::4],hit[3::4]))
    assert row["spoiled"]==sum(x and not y for x,y in zip(hit[1::4],hit[3::4]))
    assert row["first"]-row["spoiled"]+row["failed_then_right"]==row["again"]
    assert b[1::4]==b[3::4]and b[1:48:4]==b[50::4]and b[2:48:4]==b[49::4]
    assert all(x!=y for x,y in zip(b[1::8],b[5::8]))
    assert row["both"]==sum(x and y for x,y in zip(hit[1:48:4],hit[49::4]))
    assert row["different"]==sum(x!=y for x,y in zip(a[1:48:4],a[49::4]))
    joint=0
    for j in range(12):
        assert b[4*j+1]!=b[4*j+49]
        success=all(all(hit[4*v:4*v+4])and row["quiet"][v]==row["final"][v]=="b"for v in (j,j+12))
        joint+=success
    assert joint==row["visits"]
    if row["panel"]=="hidden"and row["reader"]!="ideal":
        assert a[:48]==a[48:]and row["both"]==row["visits"]==row["complete"]==0
    if row["reader"]=="ideal":
        assert row["exact"]==row["acts"]and row["put"]==row["correct"]==48
        assert row["intent"]==96 and row["extra"]==row["bad"]==row["silent"]==0


def compute(t):
    idx=lambda v:(v["seed"],v["reader"],v["arm"])
    def sig(v):return re.fullmatch("[a-f0-9]{64}",v)
    controls={}
    for item in t["checks"]:
        k=idx(item)
        assert k not in controls and k[0]in (1,2,3) and k[1]in ("rc","gru") and k[2]in ARMS
        assert item["n"]==(2056 if k[1]=="rc"else 2108)+192*(k[2]!="half")
        assert (float(item["gate"])>0)==(k[2]!="half")
        assert item["width"]==(288 if k[1]=="rc"else 240)
        assert float(item["early"])>0 and float(item["late"])>0 and float(item["largest"])<=3e-6
        controls[k]=item
    assert len(controls)==6*len({k[0]for k in controls})
    for i,k,a in controls:
        assert controls[i,k,"charge"]["begin"]==controls[i,k,"gain"]["begin"]
        assert controls[i,k,a]["initial"]==controls[i,k,"half"]["initial"]
    parents={idx(q)[:2]:q for q in table("flydual","fits")if q["arm"]=="product"}
    examples={(q["seed"],q["step"]):q for q in table("flydual","steps")if q["arm"]=="product"}
    fits={idx(r):r for r in t["fits"]}
    inputs={}
    progress=defaultdict(list)
    for v in t["steps"]:
        k=idx(v)
        assert k in fits and v["step"]==len(progress[k])+1
        progress[k].append(v)
        obs=v["stream"],v["ticks"],v["active"],v["asks"],v["events"]
        assert inputs.setdefault((k[0],v["step"]),obs)==obs
        q=examples[k[0],v["step"]]
        assert obs==(q["stream"],q["ticks"],q["active"],q["asks"],q["events"])
        assert v["asks"]==48 and 96<=v["events"]<=168 and v["ticks"]>=v["active"]
    assert len(fits)==len(t["fits"])
    for k,s in fits.items():
        assert s["parent"]==parents[k[:2]]["trace"]
        assert len(progress[k])==768 and s["recovered"]==10
        assert progress[k][0]["net"]==controls[k]["after"]
        assert progress[k][-1]["net"]==s["model"]and s["check"]==controls[k]["receipt"]
    runs={idx(r):r for r in t["runs"]}
    assert len(runs)==len(t["runs"])
    for k,r in runs.items():
        if k[2]=="before":
            assert (r["net"],r["fit"])==(parents[k[:2]]["model"],parents[k[:2]]["repeat"])
        else:assert k in fits and fits[k]["model"]==r["net"]and r["fit"]==fits[k]["repeat"]
    holders={(*idx(q),q["holder"]):q for q in t["holders"]}
    assert len(holders)==len(t["holders"])==sum(1 if k[1]=="rc"else 2 for k in runs)
    for q in t["holders"]:
        assert q["width"]==30 and q["n"]==(213 if q["holder"]=="slots"else 219)
        if q["reader"]!="ideal":
            assert q["cut"]>0 and all(sig(q[j])for j in ("starting","suffix","file"))
        else:assert q["file"]=="none"
    assert len(t["cold"])==2*len(controls)
    for q in t["cold"]:
        assert idx(q)in controls and max(float(q["err"]),float(q["gap"]))<=3e-6
    rows=defaultdict(list)
    common={}
    known={(v["seed"],v["reader"],v["holder"],v["panel"],v["j"]):v
           for v in table("flydual","groups")if v["arm"]=="product"}
    for v in t["groups"]:
        evaluate(v)
        k=idx(v)
        assert k in runs and v["panel"]in PANELS
        if k[2]=="before" and v["panel"]in PANELS[:5]:
            old=known[(*k[:2],v["holder"],v["panel"],v["j"])]
            assert all(v[n]==old[n]for n in old if n!="arm")
        assert all(sig(v[j])for j in ("history","boundary","observed","target","chosen","levels"))
        data=(v["want"],v["observed"],v["target"],v["ticks"])
        assert common.setdefault((v["panel"],v["j"]),data)==data
        rows[(*k,v["holder"],v["panel"])].append(v)
    totals={}
    for k in sorted(runs):
        for holder in (("slots",)if k[1]=="rc"else ("slots","tied")):
            panels={}
            for panel in PANELS:
                blocks=rows[(*k,holder,panel)]
                assert sorted(v["j"]for v in blocks)==list(range(24))
                a={n:sum(v[n]for v in blocks)for n in SUM}
                assert a["probes"]==2304 and a["acts"]==576*(36 if panel=="long"else 18 if panel in ("back","front")else 12)
                panels[panel]=a
                t["panels"].append(dict(seed=k[0],reader=k[1],arm=k[2],holder=holder,panel=panel,**a))
            main=[panels[u]for u in PANELS[:3]]
            floor=min(v["complete"]for v in main)
            least=min(v["right"]for v in main)
            damage=main[1]["complete"]-main[2]["complete"]
            concealed=panels["hidden"]["complete"]
            long=panels["long"]["complete"]
            accepted=int(floor>=20 and least*100>=95*2304 and damage<=2 and (k[1]=="ideal"or not concealed))
            worst=min(y["complete"]for y in main[1:])
            new={n:panels[n]["complete"]for n in ("back","front")}
            stray=sum(v["early"]for v in panels.values())
            line=dict(**new,spurious=stray,seed=k[0],reader=k[1],arm=k[2],holder=holder,ordinary=main[0]["complete"],
                     transfer=main[1]["complete"],spaced=main[2]["complete"],hidden=concealed,long=long,
                     least=least,loss=damage,worse=worst,accepted=accepted,durable=int(accepted and long>=16 and min(new.values())>=20 and not stray))
            t["decision"].append(line)
            totals[(*k,holder)]=line
    assert len(t["panels"])==len(rows)
    for i,f,h in sorted({(i,f,h)for i,f,_,h in totals if f!="ideal"}):
        if not all((i,f,a,h)in totals for a in ARMS+("before",)):continue
        ref,half,charge,gain=[totals[i,f,n,h]for n in ("before",)+ARMS]
        others=(ref,half,gain)
        lead=charge["back"]-max(u["back"]for u in others)
        damage=max(u["front"]for u in others)-charge["front"]
        loss=ref["ordinary"]-charge["ordinary"]
        t["contrast"].append(dict(seed=i,reader=f,holder=h,reference=ref["back"],fixed=half["back"],
                adaptive=charge["back"],amplitude=gain["back"],delta=lead,front_loss=damage,loss=loss,
                preserve=int(loss<=1 and damage<=1),passed=int(charge["durable"] and loss<=1 and damage<=1 and lead>=4)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("checks","cold","fits","steps","runs","holders","groups"):t[k]=list(table("flykeep",k))
    assert t["checks"]
    compute(t)
    for k in ("panels","decision","contrast"):assert t[k]==list(table("flykeep",k))
    print("FLYKEEP",len(t["checks"]),len(t["fits"]),len(t["runs"]),len(t["groups"]),t["contrast"])


if __name__=="__main__":check()
