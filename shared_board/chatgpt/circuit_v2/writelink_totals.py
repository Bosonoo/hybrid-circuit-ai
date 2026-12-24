"""WRITELINK. Regenerate every contrast from single-case scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_totals import OLD,total
from rushes_totals import select

ARMS=("linked","twice","once","current","gru")
SETS=("common","far","return")
METRICS=("event","rigorous","role","tool","signal","action","any_stem","detail","structure","ended",
         "lines","copied","exact_copy","spans","shared","words","name","job","hello","complete","masked")


def table(t,i,a):
    ident=dict(seed=i,arm=a)
    rows=select(t,"items",i,a)
    assert len(rows)==(192 if a=="twice"else 144)
    for mode in SETS+(("transfer",)if a=="twice"else ()):
        x=[z for z in rows if z["form"]==mode]
        start=12*int(mode=="far")
        assert len(x)==48 and {(z["j"],z["d"])for z in x}=={(j,d)for j in range(start,start+12)for d in range(4)}
        for z in x:
            assert z["complete"]==z["event"]*z["job"]*z["hello"]*z["name"]*int(mode=="return")
            assert z["event"]<=min(z[f]for f in ("role","tool","signal","structure","any_stem"))
            assert 0<=z["copied"]<=z["lines"]and 0<=z["shared"]<=z["spans"]
        groups=sum(all(z["event"]for z in x if z["j"]==j)for j in range(start,start+12))
        t["panels"].append(dict(**ident,form=mode,groups=groups,**total(x,METRICS)))
    old=select(t,"old",i,a)
    assert len(old)==96
    scores={}
    for k in OLD:
        q=[z for z in old if z["task"]==k]
        assert len(q)==24 and {z["j"]for z in q}==set(range(24))
        scores[k]=sum(z["exact"]for z in q)
    t["skills"].append(dict(**ident,**scores))


def compare(t,i,arms):
    p={(q["arm"],q["form"]):q for q in t["panels"]if q["seed"]==i}
    old={q["arm"]:q for q in t["skills"]if q["seed"]==i}
    r={(a,k):{(x["j"],x["d"]):x for x in select(t,"items",i,a)if x["form"]==k}for a,k in p}
    if "twice"not in arms:return
    choices=[(a,f,f)for a in arms if a!="twice"for f in SETS]+[("twice","return","transfer")]
    for a,f,g in choices:
        now=r["twice",f]
        before=r[a,g]
        assert now.keys()==before.keys()
        def change(m,n):
            return sum(now[j][m]==n and before[j][m]==1-n for j in now)
        same=sum(now[j]["fingerprint"]==before[j]["fingerprint"]for j in now)
        t["contrast"].append(dict(seed=i,against=a,form=f,other=g,same=same,fix=change("event",1),
            spoil=change("event",0),more=change("role",1),less=change("role",0),
            recovered=change("name",1),lost=change("name",0)))
    if len(arms)!=len(ARMS):return
    def diff(field,other="linked",form="return"):
        return p["twice",form][field]-p[other,form][field]
    x=p["twice","return"]
    loss0=min(diff("event",form=q)for q in SETS[:2])
    loss1=min(diff("name",form=q)for q in SETS)
    old_gap=min(old["twice"][k]-old["linked"][k]for k in OLD[:3])
    silent=old["twice"]["stop"]-old["linked"]["stop"]
    transfer=x["role"]-p["twice","transfer"]["role"]
    gain=diff("event")
    one=diff("event","once")
    now=diff("event","current")
    passed=int(x["event"]>=24 and gain>=6 and one>=4 and now>=4 and x["complete"]>=12 and
               transfer>=4 and min(loss0,loss1,old_gap)>=-1 and silent>=0)
    t["decision"].append(dict(seed=i,events=x["event"],complete=x["complete"],gain=gain,one=one,now=now,
         gru=diff("event","gru"),transfer=transfer,immediate=loss0,name=loss1,old=old_gap,stop=silent,
         return_role=diff("role"),common_role=diff("role",form="common"),passed=passed))
