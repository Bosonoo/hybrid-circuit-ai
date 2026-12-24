"""TINBOX. Reconstruct the four outcomes for every story from the public judgments."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
from test_education_public import table as education,key

DATA=("audit","attempts","visits","turns","runs")
GOALS=("both","story","complete")


def assess(t):
    sources={u["arm"]:u for u in education("sources")}
    assert len(t["audit"])==2
    for z in t["audit"]:
        v=sources[z["arm"]]
        assert z["matched"]==0 and z["selection"]==v["selection"] and z["n"]==v["train"]
        assert z["questions"]==75
    origin={s["seed"]:s["writer"]for s in education("stream")}
    writers={key(u):u for u in education("blocks")}
    measurements={}
    for q in t["attempts"]:
        k=key(q)
        assert k not in measurements
        measurements[k]=q["replayed"]
    sets=defaultdict(dict)
    for r in t["visits"]:
        v=sets[key(r)]
        j,k,d=r["j"],r["k"],r["r"]
        assert j in range(12) and k in (0,1)and d in (0,1)and (j,k,d)not in v
        assert r["both"]==r["current"]*r["original"]
        assert r["name"]==int(r["choice"]>0)
        assert r["story"]==r["place_written"]*r["tin"]*r["cast"]*r["device"]*r["used"]*r["ending"]*r["freed"]
        assert r["complete"]==r["story"]*r["recall"]*r["side"]*r["reason"]*r["both"]
        assert r["recall"]<=r["name"] and r["used"]<=r["name"]and r["reason"]<=r["place"]
        assert r["ending"]<=int(20<=r["size"]<=120)
        v[j,k,d]=r
    parts=defaultdict(dict)
    for q in t["turns"]:
        h=q["turn"]
        assert h in range(7)and 0<=q["length"]<=(32,96,32,48,256,32,48)[h]
        assert (q["r"]==-1)==(h<3)
        z=q["j"],q["k"],q["r"],h
        family=parts[key(q)]
        assert z not in family
        family[z]=q
    runs={key(z):z for z in t["runs"]}
    assert set(runs)==set(sets)==set(parts)=={k for k,r in measurements.items()if r}
    for identity,z in sorted(runs.items()):
        i,a,n=identity
        tag=dict(seed=i,arm=a,step=n)
        assert a in ("instruction_following","chat","parent")
        if not n:
            assert a=="parent"and z["writer"]==origin[i]
        else:
            w=writers[identity]
            assert z["writer"]==w["writer"]and z["source"]==w["receipt"]
        u=sets[identity]
        r=parts[identity]
        assert len(u)==48 and len(r)==264
        prefix={"name":"names","reason":"reasons","side":"sums"}
        totals={label:sum(row[k]for row in u.values()if row["r"]==0)for k,label in prefix.items()}
        for (j,b,d),x in u.items():
            for g in (*prefix.keys(),"choice","place"):
                assert x[g]==u[j,b,1-d][g]
            for k,g in [("blocked","blocked"),("caps","cap"),("empty","blank")]:
                assert x[k]==sum(r[j,b,d if h>=3 else -1,h][g]for h in range(7))
        totals["choices"]=len({v["choice"]for v in u.values()}-{0})
        for k in ("current","original","both","story","recall","neighbor","complete"):
            totals[k]=sum(v[k]for v in u.values())
        for k in GOALS:
            totals[k+"_all"]=sum(all(v[k]for v in u.values()if v["j"]==j)for j in range(12))
        assert all(z[k]==v for k,v in totals.items())
        for h in range(7):
            bucket=[v for v in r.values()if v["turn"]==h]
            assert len(bucket)==(24 if h<3 else 48)
            t["delivery"].append(dict(**tag,turn=h,count=len(bucket),
                     **{k:sum(r[k]for r in bucket)for k in ("length","blank","cap","blocked")}))
        if not n or (i,"parent",0)not in runs:continue
        parent=runs[i,"parent",0]
        prior=sets[i,"parent",0]
        for k in (*GOALS,"recall","reason","current","original","side"):
            delta=[q[k]-prior[j][k]for j,q in u.items()if not q["r"]or k not in ("side","reason")]
            t["delta"].append(dict(**tag,question=k,comparisons=len(delta),repairs=delta.count(1),
                                spoils=delta.count(-1),net=sum(delta)))
        worst=min(sum(q["recall"]-prior[k]["recall"]for k,q in u.items()if q["r"]==b)for b in (0,1))
        gain=totals["complete_all"]-parent["complete_all"]
        sums=totals["sums"]-parent["sums"]
        success=(totals["both_all"]>=6 and totals["complete_all"]>=3 and gain>=2 and sums>=-1
                 and worst>=-1 and totals["choices"]>=4)
        t["decision"].append(dict(**tag,locations=totals["both_all"],complete=totals["complete_all"],
                     gain=gain,valid=totals["choices"],sums=sums,worst_recall=worst,screen=int(success)))


if __name__=="__main__":
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in DATA:t[name]=list(table("tinbox",name))
    assert t["runs"]
    assess(t)
    for name in ("delivery","delta","decision"):
        assert t[name]==list(table("tinbox",name)),name
    print("TINBOX",len(t["runs"]),len(t["visits"]),len(t["turns"]))
