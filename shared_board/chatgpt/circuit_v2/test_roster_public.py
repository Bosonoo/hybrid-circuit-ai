"""ROSTER. Distinguish a wrong guess from a specific conflicting practice answer."""
import sys
from fractions import Fraction
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table
import tramline_cases as tr
from tramline_cases import c

OBS=(0,100,1000,4000,8000,12000,16000,24000,32000)


def measure(kind,i,arm,step,panel,values,correct):
    assert kind in ("grover","tramline")and panel in (1,2)and step in OBS
    groups=c.deck()
    origin=defaultdict(set)
    service=defaultdict(set)
    for (x,y,z),target in zip(groups[0],c.labels("shuffled"if arm=="shuffled"else"rc")[0],strict=True):
        origin[x].add(target)
        service[y].add(target)
    abc="abcdefghijklmnopqrstuvwxy"
    guess=[abc.index(j)for j in values.replace(".","")]
    assert values==tr.code("".join(abc[z]for z in guess))
    n=len(guess)
    misses=[]
    ties=outside=right=0
    for (x,y,z),g in zip(groups[panel],guess,strict=True):
        if arm!="shuffled":assert z not in origin[x]|service[y]
        if g==23:ties+=1
        elif g==24:outside+=1
        elif g==z:right+=1
        else:misses.append((x,y,z,g))
    assert right==int(correct)
    score=Counter()
    hist=Counter(g for x,y,z,g in misses)
    common=Fraction()
    total=0
    m=len(misses)
    for x,y,z,g in misses:
        hit=(origin[x]&service[y])-{z}
        score["both"if g in hit else "seat"if g in origin[x]else "route"if g in service[y]else "neither"]+=1
        total+=len(hit)
        common+=Fraction(sum(hist[k]for k in hit),m-hist[z])
    assert right+ties+outside+sum(score.values())==n
    uniform=Fraction(total,22)
    surplus=score["both"]-max(common,uniform)
    # Use integer millionths of expectations so a public recount uses exact equality.
    return dict(model=kind,arm=arm,seed=i,step=step,panel=c.SETS[panel],size=n,right=right,
        ties=ties,other=outside,wrong=m,both=score["both"],origin=score["seat"],
        service=score["route"],neither=score["neither"],expected_uniform=round(uniform*10**6),
        expected_popular=round(common*10**6),distinct=len(hist),flag=int(m>=80 and 10*surplus>=m))


def grade():
    rows=[]
    def visit(kind,p,r,field,gold,step):
        rows.append(measure(kind,r["seed"],r["arm"],step,p,r[field],r[gold]))
    for v in table("grover","series"):
        if v["step"]in OBS:visit("grover",1,v,"monitor_answers","monitor",v["step"])
    for v in table("grover","fits"):visit("grover",2,v,"reserved_answers","reserved",OBS[-1])
    for v in table("tramline","steps"):
        if v["step"]in OBS:visit("tramline",1,v,"monitor_code","monitor",v["step"])
    for v in table("tramline","forms"):
        if v["form"]==0:visit("tramline",2,v,"unmasked","raw",OBS[-1])
    key=lambda v:(v["model"],v["arm"],v["seed"],v["step"],v["panel"])
    assert len({key(v)for v in rows})==len(rows)
    rows.sort(key=key)
    seen=defaultdict(list)
    for v in rows:
        if v["panel"]=="reserved":
            seen[v["model"],v["arm"]].append(v)
    marks=[]
    for (kind,arm),group in seen.items():
        assert len(group)<=3
        n=sum(z["flag"]for z in group)
        if len(group)==3:assert sorted(z["seed"]for z in group)==[1,2,3]
        marks.append(dict(model=kind,arm=arm,checked=len(group),marked=n,verdict=int(n==3)if len(group)==3 else -1))
    return rows,marks


def emit():
    import report
    rows,marks=grade()
    for name,vals in (("cells",rows),("decisions",marks)):
        if vals:report.output("roster_"+name+"_001.csv",vals)
    print("ROSTER",len(rows),marks)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    rows,marks=grade()
    assert rows and marks
    assert rows==list(table("roster","cells")) and marks==list(table("roster","decisions"))
    print("ROSTER",len(rows),marks)
