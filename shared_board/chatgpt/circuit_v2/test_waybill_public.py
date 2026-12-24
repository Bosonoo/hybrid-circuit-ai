"""WAYBILL. Re-execute the exchange world and require complete opposing histories."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waybill_cases as c
from test_propername_public import table
from test_education_public import table as school

INPUT=("courses","training","curve","attempts","runs","visits","retention","prior")
OUTPUT=("shortcuts","panels","changes","selection")
METRICS=("name","direct","after","separate","together")


def grade(t):
    deck=c.issue()
    assert c.seal(deck)=="039be6a31c2a55f5be93edf840d340936256c6b7abcf6d548a89f5857eff9a7e"
    for kind in c.CONDITIONS:
        plans=[q for q in deck if q["kind"]==kind]
        for k in ("start_ok","last_ok","one_ok","two_ok"):
            v=[c.shortcut(z)[k]for z in plans]
            t["shortcuts"].append(dict(kind=kind,rule=k,hits=sum(v),groups=sum(all(v[j:j+6])for j in range(0,144,6))))
    courses={k["seed"]:k for k in t["courses"]}
    assert set(courses)=={1,2,3}
    for i,v in courses.items():
        assert v["deck"]==c.seal(deck) and v["real"]+v["possible"]==60000
        assert v["short"]!=v["linked"] and v["longest"]<=256
    trained={(q["seed"],q["arm"]):q for q in t["training"]}
    curve=defaultdict(list)
    for q in t["curve"]:
        i,a=k=q["seed"],q["arm"]
        assert q["step"]==1+len(curve[k]) and q["old_labels"]>0
        if (i,"short") in trained and a=="linked":
            y=curve[i,"short"][q["step"]-1]
            assert all(q[n]==y[n]for n in ("labels","old_labels","rate"))
        curve[k].append(q)
    assert set(curve)==set(trained)
    for (i,a),v in trained.items():
        rows=curve[i,a]
        assert v["course"]==courses[i]["plan"] and len(rows)==1000 and v["restored"]==10
        assert abs(float(rows[-1]["rate"])-.00003)<1.e-10
        assert sum(u["labels"]for u in rows)==courses[i]["labels"]
        assert sum(u["old_labels"]for u in rows)==courses[i]["rehearsal"]
    grades={}
    prev=defaultdict(dict)
    for v in t["retention"]:
        i,a=v["seed"],v["arm"]
        old=prev[i,a]
        task=v["task"],v["j"]
        assert task not in old
        old[task]=v["exact"]
    parents={s["seed"]:s["writer"]for s in school("stream")}
    original=defaultdict(dict)
    for r in school("old"):
        if r["arm"]=="parent":original[r["seed"]][r["task"],r["j"]]=r["exact"]
    cases=defaultdict(list)
    for row in t["visits"]:cases[row["seed"],row["arm"]].append(row)
    assert set(cases)==set(prev)=={(q["seed"],q["arm"])for q in t["attempts"]if q["replayed"]}
    ids={}
    for q in t["runs"]:
        i,a=k=q["seed"],q["arm"]
        assert k not in grades and q["plan"]==courses[i]["plan"]
        assert q["writer"]==(parents[i] if a=="parent"else trained[k]["combined"])
        assert q["questions"]==ids.setdefault("prompts",q["questions"])
        assert len(cases[k])==1008 and len(prev[k])==96
        if a=="parent":assert prev[k]==original[i]
        groups=defaultdict(list)
        for u,expect in zip(cases[k],deck,strict=True):
            assert all(u[l]==expect[l]for l in ("kind","j","side","initial"))
            assert (u["sum"]!=-1)==(u["kind"]=="interrupted")
            for field in ("name","direct","after"):
                def get(key):
                    return u[field+"_"+key]
                assert get("truth")==c.ROLES.index(c.independent(expect["roster"],expect["events"])[expect["title"]])
                assert (get("first")==get("truth"))==bool(get("actor"))
                assert get("exact")<=get("actor")*get("stop")*(1-get("rival"))
                assert 0<=get("pieces")<=(12 if field=="name"else 64)
                if field!="name":
                    expected=get("actor")*(1-get("rival"))*get("action")*get("place")*get("shape")*get("opened")*get("goal")*get("key")
                    assert get("exact")==expected and get("shape")<=get("stop")
            groups[u["kind"]].append(u)
        results=grades[k]={}
        for kind,panel in groups.items():
            v=dict(seed=i,arm=a,kind=kind)
            assert len(panel)==144
            score=lambda field:[q[field+"_exact"]for q in panel]
            name,direct,after=map(score,METRICS[:3])
            both=lambda p,l:[u*v for u,v in zip(p,l,strict=True)]
            for label,z in zip(METRICS,(name,direct,after,both(name,direct),both(name,after)),strict=True):
                complete=[int(all(z[j:j+6]))for j in range(0,144,6)]
                results[kind,label]=complete
                v[label]=sum(z)
                v[label+"_groups"]=sum(complete)
            for field in ("name","direct","after"):
                for part in ("stop","rival","actor","echo","words","blocked"):
                    v[field+"_"+part]=sum(r[field+"_"+part]for r in panel)
            v["sums"]=sum(max(0,r["sum"])for r in panel)
            v["helped"]=sum(x and not y for x,y in zip(after,direct))
            v["hurt"]=sum(y and not x for x,y in zip(after,direct))
            t["panels"].append(v)
    assert len(grades)==len(cases)
    for i,a in sorted(grades):
        for comp in ("parent","short"):
            if a==comp or a=="parent"or(i,comp)not in grades:continue
            for (kind,skill),out in sorted(grades[i,a].items()):
                base=grades[i,comp][kind,skill]
                diff=[x-y for x,y in zip(out,base)]
                t["changes"].append(dict(seed=i,arm=a,control=comp,kind=kind,skill=skill,
                   repairs=diff.count(1),spoils=diff.count(-1),delta=sum(diff)))
        if a!="linked"or any((i,f)not in grades for f in ("parent","short")):continue
        v=lambda kind,goal="name",mode=a:sum(grades[i,mode][kind,goal])
        delta=lambda kind,goal="name":v(kind,goal)-v(kind,goal,"short")
        scores=lambda f:[sum(k for (task,_),k in prev[i,f].items()if task==u)for u in sorted({x[0]for x in prev[i,a]})]
        worst=min(x-y for x,y in zip(scores(a),scores("parent"),strict=True))
        memory=v("six")>=12 and delta("six")>=4 and delta("two")>=-2 and min(v("wording"),v("twelve"))>=8
        story=v("six","separate")>=8 and delta("six","separate")>=3 and v("interrupted","separate")>=4 and worst>=0
        t["selection"].append(dict(seed=i,first=v("two"),six=v("six"),gain=delta("six"),
            longer=v("twelve"),wording=v("wording"),independent=v("six","separate"),
            transfer=v("roster"),interrupted=v("interrupted","separate"),lowest_earlier_delta=worst,
            teaching=int(memory),paragraph=int(story)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for field in INPUT:t[field]=list(table("waybill",field))
    grade(t)
    for field in OUTPUT:assert list(table("waybill",field))==t[field],field
    print("WAYBILL",len(t["training"]),len(t["runs"]),len(t["visits"]),t["selection"])
