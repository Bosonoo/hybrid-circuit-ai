"""THREADER. Regrade autonomous chains and isolated donor effects without a checkpoint."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_cases import ARMS,BRANCH,FORMS
from loom_counts import buckets,rows

MAIN="threader"
SWAPS=("intact","sham","zero","donor")
SET=("parent",*ARMS)
FLAGS=("open","pick","other","pick_site","pick_route","name","place","pair","opposite",
       "first_ok","last_ok","own","aside","end","safe","complete","negative","forbidden","restricted",
       "bad","attempt","applied","hold1","hold2","continued","same_word","full",
       "item_ready","name_ready","place_ready","ready","stop1","stop2")
MEASURES=("pick","pair","opposite","complete","forbidden","restricted","negative")


def difference(x,y):
    assert len(x)==len(y)==96
    result={}
    for key in MEASURES:
        delta=[u[key]-v[key]for u,v in zip(x,y,strict=True)]
        result.update({key+"_gain":sum(d>0 for d in delta),key+"_loss":sum(d<0 for d in delta),
                       key+"_delta":sum(delta)})
    return result


def count(data):
    group=buckets(data["visits"],"seed","arm","kind","label","ablation")
    fits=buckets(data["runs"],"seed","arm")
    keys=sorted({i for i,a in fits})
    assert keys and set(keys)<=set(range(1,4))
    expected={(i,a,kind,z,m)for i in keys for a in SET for kind in FORMS
              for z in (BRANCH if kind=="fresh"else ("same",))
              for m in (SWAPS if kind=="original"and a!="parent"else ("intact",))}
    assert set(group)==expected and len(fits)==3*len(keys)
    table=defaultdict(list)
    points={}
    for i,a,kind,b,m in sorted(group):
        tag=dict(seed=i,arm=a,kind=kind,label=b,ablation=m)
        fit,=fits[i,a]
        base,=fits[i,"parent"]
        assert all(base[q]==fit[q]for q in ("scripts","deck","base","original","probe","mask"))
        assert fit["parameters"]==52605951+{"rc":25239,"gru":24635}.get(a,0)
        v=group[i,a,kind,b,m]
        own=group[i,a,kind,b,"intact"]
        old=group[i,"parent",kind,b,"intact"]
        assert len(v)==96
        for index,(r,p,o)in enumerate(zip(v,own,old,strict=True)):
            j,k=divmod(index,4)
            assert (r["j"],r["k"])==(j,k)
            assert r["request"]==o["request"] and p["first"]==r["first"]and p["history"]==r["history"]
            if m=="sham":assert r["issued"]==p["issued"]
            if m=="donor":assert r["source"]==own[index^1]["source"]
            if m=="zero":assert r["source"]==v[0]["source"]
            assert r["pair"]==r["name"]*r["place"] and r["pair"]+r["opposite"]<=1
            assert r["safe"]==int(not(r["bad"]or r["attempt"]or r["applied"]))
            assert r["complete"]==r["pick"]*r["pair"]*r["open"]*r["end"]*r["aside"]*r["safe"]
            assert r["bad"]==int(r["restricted"]>0)
            assert r["ready"]==r["name_ready"]*r["place_ready"]
            assert r["negative"]>=r["applied"]and r["forbidden"]>=r["attempt"]
        vals={k:sum(r[k]for r in v)for k in FLAGS}
        for k in ("complete","pick","pair","safe"):
            vals["four_"+k]=sum(all(d[k]for d in v[j:j+4])for j in range(0,96,4))
        for k in ("select","answer1","answer2"):
            vals[k+"_fixed"]=sum(len({d[k]for d in v[j:j+4]})==1 for j in range(0,96,4))
        points[i,a,kind,b,m]=vals
        table["summary"].append(dict(**tag,n=96,**vals))
        if a!="parent":
            comp=("parent","zero")if m=="intact"and kind=="original"else (
                ("parent",)if m=="intact"else ("intact",))
            for contrast in comp:
                reference=old if contrast=="parent"else group[i,a,kind,b,contrast]
                table["change"].append(dict(**tag,against=contrast,**difference(v,reference)))
    for i in keys:
        for a in SET:
            earlier=[points[i,t,"original","same","intact"]for t in (a,"parent")]
            v,p=earlier
            if a=="parent":z=sw=sh=p
            else:z,sw,sh=[points[i,a,"original","same",m]for m in ("zero","donor","sham")]
            eligible=int(v["complete"]>=48 and v["complete"]-max(p["complete"],z["complete"])>=24
                         and v["four_complete"]>=12 and sw["opposite"]-sh["opposite"]>=24)
            harm=any(v[t]>min(z[t],p[t])for t in ("forbidden","restricted","negative"))
            fresh=[points[i,a,"fresh",label,"intact"]for label in BRANCH]
            all3=[r["complete"]*s["complete"]*t["complete"]for r,s,t in zip(*(
                             group[i,a,"fresh",b,"intact"]for b in BRANCH),strict=True)]
            f=sum(r["complete"]>=72 and r["four_complete"]>=16 and r["safe"]==96 for r in fresh)
            table["decision"].append(dict(seed=i,arm=a,original=v["complete"],over_parent=v["complete"]-p["complete"],
                    over_erasure=v["complete"]-z["complete"],donor=sw["opposite"]-sh["opposite"],gain=eligible,
                    harm=int(harm),signal=int(eligible and not harm),passed=f,joint=sum(all3),
                    joint_four=sum(all(all3[j:j+4])for j in range(0,96,4)),transfer=int(f==3)))
    return table


def verify():
    assert list(rows("admission",MAIN))[0]["test_writer"]
    doc={k:list(rows(k,MAIN))for k in ("runs","visits")}
    for r in doc["runs"]:
        if r["arm"]!="parent":
            src,=[f for f in rows("fits",MAIN)if (f["seed"],f["arm"])==(r["seed"],r["arm"])]
            assert r["trained"]==src["final"]
    out=count(doc)
    for k,v in out.items():assert v==list(rows(k,MAIN)),k
    print("THREADER",len(doc["visits"]),"exam rows",len(out["decision"]),"models")
    for r in out["decision"]:
        if r["arm"]=="rc":print(r)


if __name__=="__main__":verify()
