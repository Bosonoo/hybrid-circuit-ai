"""LOOKVALUE. Exchange just the assignment of checks inside a matched question.

Public replay. Requires only Python and the FLYDESK and CARRYON item and summary
tables, original and revised. No source manuscripts or model code needed.
"""
from collections import Counter, defaultdict
from pathlib import Path
from hashlib import sha256
from itertools import product
import argparse
import csv
import io

ROOT=Path(__file__).resolve().parent/"metrics"
COURSES=("flydesk","flydeskr","carryon","carryonr")
KEYS=("course","actor","phase")
LARGE="onceballadlarge"


def per_case(r,phase):
    k=phase+"_"
    q=lambda name:int(r[k+name])
    if phase=="later":
        present=int(r["reached"])
        eligible=int(r["different"])*int(r["valid"])*present*int(r["forced_call"])
        read=lambda name:int(r[name])
        decision=read("called")
        view=read("seen")
    else:
        present=q("cases")
        eligible=int(r["different"])*present*q("required")*(int(r["aside"]) if phase=="read" else 1)
        read=q
        decision=q("proposed")
        view=q("file")
    yes,no,normal=map(read,("forced","deny","own"))
    assert all(x in (0,1) for x in (yes,no,normal,decision,eligible,view))
    assert normal==(yes if decision else no)
    assert view<=decision
    return dict(present=present,eligible=eligible,take=decision,view=view,
                yes=yes,no=no,own=normal,strict=read("strict"),benefit=yes-no)


def pair(a,b):
    assert all(x["own"]==x["no"]+x["benefit"]*x["take"] for x in (a,b))
    moved=a["take"]!=b["take"]
    old=a["own"]+b["own"]
    new=a["no"]+b["no"]+a["benefit"]*b["take"]+b["benefit"]*a["take"]
    delta=old-new
    assert delta==(a["take"]-b["take"])*(a["benefit"]-b["benefit"])
    ok=a["eligible"]*b["eligible"]
    result=dict(eligible=ok,different_benefit=ok*int(a["benefit"]!=b["benefit"]),
        split=ok*int(moved),helps=ok*int(delta>0),hurts=ok*int(delta<0),
        decisive=ok*int(delta!=0),swing=delta*ok,actual=old*ok,opposite=new*ok,
        coin_twice=ok*(old+new),best=ok*max(old,new),worst=ok*min(old,new))
    for key in ("take","view","yes","no","own","strict","benefit"):
        for i,x in enumerate((a,b)):
            result[key+str(i)]=x[key]
    return result


def one(rows):
    assert len(rows)==24
    z=Counter()
    for q in rows:
        z["available"]+=q["present"]
        z["requests"]+=q["take"]
        z["views"]+=q["view"]
        z["strict"]+=q["strict"]
        z["always"]+=q["yes"]
        z["never"]+=q["no"]
        z["observed"]+=q["own"]
        take=q["take"]
        effect=q["benefit"]
        z["repair"]+=take*int(effect>0)
        z["damage"]+=take*int(effect<0)
        z["neutral"]+=take*int(effect==0)
        z["missed"]+=(1-take)*int(effect>0)
        z["avoided"]+=(1-take)*int(effect<0)
    assert z["repair"]+z["damage"]+z["neutral"]==z["requests"]
    assert z["observed"]==z["never"]+z["repair"]-z["damage"]
    assert z["always"]==z["observed"]+z["missed"]-z["avoided"]
    return dict(z)


def invitation(t,tag,rows):
    assert len(rows)==24
    data={(int(x["j"]),int(x["draw"])):per_case(x,tag["phase"]) for x in rows}
    summary=one(list(data.values()))
    events=[]
    for j in range(12):
        result=pair(data[j,0],data[j,1])
        events.append(result)
        t["pairs"].append(dict(**tag,j=j,**result))
    totals={k:sum(x[k] for x in events) for k in (
        "eligible","different_benefit","split","helps","hurts","decisive","swing",
        "actual","opposite","coin_twice","best","worst")}
    assert totals["actual"]-totals["opposite"]==totals["swing"]
    assert totals["actual"]*2-totals["coin_twice"]==totals["swing"]
    passed=int(totals["decisive"]>=2 and totals["helps"]>totals["hurts"] and totals["swing"]>=2)
    t["fits"].append(dict(**tag,**summary,**totals,passed=passed))


def exchange(values):
    # Every occurrence of an invitation shares one sign across seeds within this family.
    valid=[b for b in values if b]
    assert len(values)==12
    actual=sum(values)
    null=[sum(x*y for x,y in zip(s,valid)) for s in product((-1,1),repeat=len(valid))]
    return dict(nonzero=len(valid),swing=actual,possibilities=len(null),
        at_least=sum(y>=actual for y in null),opposite_tail=sum(y<=-abs(actual) for y in null),
        min_leave_one_out=min(actual-y for y in values),max_leave_one_out=max(actual-y for y in values))


def load(t,name):
    out=[]
    files=sorted(ROOT.glob(name+"_*.csv"))
    assert files
    for f in files:
        data=f.read_bytes().replace(b"\r\n",b"\n")
        rows=list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        t["sources"].append(dict(file=f.name,rows=len(rows),sha256_lf=sha256(data).hexdigest()))
        out.extend(rows)
    return out


def build():
    t=defaultdict(list)
    for course in COURSES:
        direct=course.startswith("fly")
        summaries=load(t,course+"_summary")
        entries=load(t,course+("_items" if direct else "_cases"))
        groups=set()
        for s in summaries:
            if int(s.get("without_boundary","0")) or not int(s["complete"])*int(s["restart"]):
                continue
            a,i=s["actor"],s["seed"]
            assert (a,i) not in groups
            groups.add((a,i))
            subset=[x for x in entries if x["actor"]==a and x["seed"]==i]
            for phase in (("write","read") if direct else ("later",)):
                invitation(t,dict(course=course,actor=a,phase=phase,seed=int(i)),subset)
                z=t["fits"][-1]
                cols=("own","deny","forced","strict","proposed" if direct else "called","file" if direct else "seen")
                for k,y in zip(cols,("observed","never","always","strict","requests","views"),strict=True):
                    assert z[y]==int(s[phase+"_"+k if direct else k])
    tagged=lambda r:tuple(r[k] for k in KEYS)
    labels=sorted(set(map(tagged,t["fits"])))
    for label in labels:
        scores=[x for x in t["fits"] if tagged(x)==label]
        pairs=[x for x in t["pairs"] if tagged(x)==label]
        signs=[sum(x["swing"] for x in pairs if x["j"]==j) for j in range(12)]
        assert len(pairs)==12*len(scores)
        t["exchange"].append(dict(zip(KEYS,label),n=len(scores),full=int(len(scores)==3),
             all_pass=int(len(scores)==3 and all(x["passed"] for x in scores)),**exchange(signs)))
    return t


def run(write=False):
    t=build()
    for k,rows in t.items():
        stream=io.StringIO(newline="")
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        data=stream.getvalue().encode()
        dst=ROOT/("lookvalue_"+k+".csv")
        assert len(data)<920000
        if write:
            dst.write_bytes(data)
        assert dst.read_bytes().replace(b"\r\n",b"\n")==data
    print("Matched",len(t["fits"]),"sets of 24 starts and",len(t["pairs"]),"paired decisions")
    for q in t["fits"]:
        if q["actor"]==LARGE:
            print(*(q[x] for x in ("course","phase","seed","observed","never","always","requests",
                "repair","damage","strict","eligible","different_benefit","helps","hurts","swing")))
    return t


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--build",action="store_true")
    run(a.parse_args().build)
