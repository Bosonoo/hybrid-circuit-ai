"""Independent KNOTWORK recount using only the public tables and standard library."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import re
import sys


def rows(tag):
    for p in sorted((Path(__file__).resolve().parent/"metrics").glob("knotwork_"+tag+"_*.csv")):
        with p.open(encoding="utf-8",newline="")as f:
            for row in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch("-?[0-9]{1,9}",v)else v for k,v in row.items()}


def main():
    fit=list(rows("fits"))
    setups={(f["seed"],f["arm"]):f for f in fit}
    assert len(fit)==len(setups)
    history=defaultdict(list)
    for f in rows("updates"):
        assert math.isfinite(float(f["risk"])+float(f["grad"]))
        history[f["seed"],f["arm"]].append(f)
    contact=defaultdict(dict)
    for c in rows("contact"):
        pat=list(map(int,c["pattern"].split()))
        assert pat.count(3)==1 and set(pat[pat.index(3)+1:])<=set([-1])
        assert all(8<=k<4096 for k in pat[:pat.index(3)])
        contact[c["seed"]][c["word"]]=c["pattern"]
    for k,r in setups.items():
        assert len(set(contact[k[0]].values()))==r["words"]==131
        assert r["contact"]<4096 and float(r["error"])<1.e-5
        u=history[k]
        assert [z["update"]for z in u]==list(range(1,361)) and u[-1]["after"]==r["final"]
        assert all(len(r[name])==64 for name in ("training","held","initial","packet","final","witness"))
        assert r["replay"]<=r["complete"]
    packed=defaultdict(dict)
    fields="job tool effect together whole answers main tie missing invalid donor wrong_task".split()
    computed=defaultdict(lambda:dict.fromkeys(fields,0))
    for q in rows("items"):
        i=q["seed"]
        key=i,q["arm"],q["way"],q["form"]
        s=computed[key]
        assert key[:2]in setups and 0<=q["group"]<24 and q["group"]not in packed[key]
        a,b,r=[list(map(int,q[k].split()))for k in ("actual","target","activity")]
        assert len(a)==len(b)==len(r)==12
        assert all(z in contact[i]for z in b+r)
        assert all(z in contact[i]or z==-1 for z in a)
        hits=0
        donor=True
        for j in range(12):
            tie=(q["tie"]>>j)&1
            match=int(b[j]==a[j]and not tie)
            ended=(q["ended"]>>j)&1
            assert ended or a[j]==-1
            hits|=match<<j
            s[fields[j%3]]+=match
            s["main"]+=int(r[j]==b[j])
            s["answers"]+=match
            s["missing"]+=1-ended
            s["tie"]+=tie
            s["invalid"]+=int(a[j]<0)
            s["wrong_task"]+=int(not match and a[j]in b[(j//3)*3:(j//3+1)*3]and a[j]!=b[j])
            donor=donor and a[j]==b[((j//3)^1)*3+j%3]and not tie
        assert q["exact"]==hits
        packed[key][q["group"]]=hits
        s["whole"]+=int(hits==4095)
        s["together"]+=sum((hits>>t)&7==7 for t in (0,3,6,9))
        s["donor"]+=int(donor)
    seen=set()
    for q in rows("totals"):
        k=tuple(q[x]for x in ("seed","arm","way","form"))
        assert k not in seen and len(packed[k])==24
        assert all(q[f]==computed[k][f]for f in fields),(k,computed[k])
        assert 0<=float(q["mean_first"])<=1 and float(q["mean_gap"])>=0
        seen.add(k)
    assert seen==set(packed)and len(seen)==14*sum(3 if a in ("uniform","recent")else 1 for _,a in setups)
    results=list(rows("gates"))
    for g in results:
        i,a,f=g["seed"],g["arm"],g["form"]
        def get(u,p=f,w="active"):return computed[i,u,w,p]
        def level(u,p=f):return get(u,p)["whole"]
        def lift(p=f):return level("recent",p)-level("uniform",p)
        pool="pool"if a=="recent"else "uniformpool"
        bad="mispaired"if a=="recent"else "uniformbad"
        assert g["whole"]==level(a)and g["plain"]==level("gru") and g["pooled"]==level(pool)
        assert g["matched_wrong"]==level(bad)and g["recent_minus_uniform"]==lift()
        assert g["one"]==get(a,f,"one")["whole"] and g["exchanged"]==get(a,f,"exchange")["donor"]
        before=packed[i,"uniform","active",f]
        after=packed[i,a,"active",f]
        assert sum((after[j]&~before[j]).bit_count()for j in after)==g["repairs"]
        assert sum((before[j]&~after[j]).bit_count()for j in after)==g["spoiled"]
        base=get(a,"common")
        done=setups[i,a]["replay"]
        assert g["integration"]==int(done and base["answers"]>=231 and
            base["answers"]-get(bad,"common")["answers"]>=44)
        assert g["lead"]==int(min(lift("specific"),lift("front"))>=4)
        good=done and base["whole"]>=max(20,level("uniform","common")-2)
        good=good and min(level(a,p)for p in ("specific","front","novel"))>=16
        good=good and all(level(a,p)>=level(x,p)+8 for p in ("common","novel")for x in (bad,pool))
        assert g["passed"]==int(good and (a=="uniform"or g["lead"]))
    assert len(results)==28*sum(x["complete"] for x in fit if x["arm"]=="recent")
    print("KNOTWORK",len(fit),"fits",len(seen),"panels",len(results),"decisions")


if __name__=="__main__":main()
