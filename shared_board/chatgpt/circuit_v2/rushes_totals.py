"""Recount the preregistered contrasts without checkpoints."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_totals import OLD,READS,EDITS,total

ARMS=("linked","carry","now","gru")
TRACKS=("natural","sham","blank","transfer","phrasing","fresh")
DELAY=("wanted","aside","opened","quiet1","quiet2","unexpected","decision","event",
       "rigorous","whole","leak","role","tool","signal","lines","copied")
IMMEDIATE=("event","rigorous","role","tool","signal","ended","lines","copied","words","full",*READS)


def select(t,name,i,a):
    return [x for x in t[name]if x["seed"]==i and x["arm"]==a]


def table(t,i,a):
    ident=dict(seed=i,arm=a)
    details=select(t,"items",i,a)
    assert len(details)==2*96
    for f in ("common","far"):
        choices=[x for x in details if x["form"]==f]
        assert {(x["j"],x["d"])for x in choices}=={(j,d)for j in range(24)for d in range(4)}
        groups=sum(all(x["event"]for x in choices if x["j"]==j)for j in range(24))
        t["immediate"].append(dict(**ident,form=f,groups=groups,**total(choices,IMMEDIATE)))
    old=select(t,"old",i,a)
    assert len(old)==96
    scores={}
    for task in OLD:
        rows=[z for z in old if z["task"]==task]
        assert {z["j"]for z in rows}==set(range(24))
        scores[task]=sum(z["exact"]for z in rows)
    t["skills"].append(dict(**ident,**scores))
    data=select(t,"cases",i,a)
    assert len(data)==128*5+32
    by={}
    for track in TRACKS:
        rows=[z for z in data if z["track"]==track]
        n=8 if track=="fresh"else 32
        assert len(rows)==4*n
        by[track]={(z["j"],z["d"],z["edit"]):z for z in rows}
        groups={(z["j"],z["d"])for z in rows}
        assert len(groups)==n and len(by[track])==4*n
        for z in rows:
            need=int(z["edit"]!="cancel")
            assert need==z["wanted"]
            assert z["decision"]==int(z["opened"]==need)
            assert z["unexpected"]==2-z["quiet1"]-z["quiet2"]
            assert z["leak"]==z["opened"]*(1-need)
            assert z["event"]<=need*z["opened"]
            assert z["whole"]==z["aside"]*z["event"]*z["quiet1"]*z["quiet2"]
            if track!="fresh":
                parent=by["natural"][z["j"],z["d"],z["edit"]]
                assert z["history"]==parent["history"]
                if track=="sham"or (a in ("now","linked")and track in ("blank","transfer")):
                    assert z["story"]==parent["story"]
                    assert all(z[u]==parent[u]for u in DELAY)
        for label in (*EDITS,"active","total"):
            take=[r for r in rows if r["edit"]==label or label=="total"or(label=="active"and r["wanted"])]
            assert len(take)==n*(3 if label=="active"else 4 if label=="total"else 1)
            all4=sum(all(by[track][j,d,k]["decision"]for k in EDITS)for j,d in groups)
            t["summary"].append(dict(**ident,track=track,edit=label,n=len(take),groups=all4,**total(take,DELAY)))
    for kind in ("sham","blank","transfer","phrasing"):
        y=by[kind]
        x=by["natural"]
        assert x.keys()==y.keys()
        for field in ("event","decision","whole","leak"):
            cured=sum(y[j][field]>x[j][field]for j in x)
            lost=sum(y[j][field]<x[j][field]for j in x)
            different=sum(x[j]["text"]!=y[j]["text"]for j in x)
            t["swaps"].append(dict(**ident,track=kind,field=field,more=cured,less=lost,net=cured-lost,different=different))


def contrast(t,i):
    count=lambda a,name:select(t,name,i,a)
    scores={(a,x["track"]):x for a in ARMS for x in count(a,"summary")if x["edit"]=="total"}
    s=scores["carry","natural"]
    name={"carry","linked","now","gru"}
    assert len(scores)==len(ARMS)*len(TRACKS)
    rank={a:{(x["j"],x["d"],x["edit"]):x for x in count(a,"cases")if x["track"]=="natural"}for a in name}
    ok=True
    for rival in ("linked","now","gru"):
        result={}
        ordinary=scores[rival,"natural"]
        for what in ("event","whole","decision","leak","unexpected"):
            x,y=rank["carry"],rank[rival]
            assert x.keys()==y.keys()
            up=sum(x[k][what]>y[k][what]for k in x)
            down=sum(x[k][what]<y[k][what]for k in x)
            change=s[what]-ordinary[what]
            if what!="unexpected":assert change==up-down
            result.update({what:change,what+"_up":up,what+"_down":down})
        if rival!="gru":ok&=result["event"]>=10 and result["whole"]>=6
        t["compare"].append(dict(seed=i,other=rival,**result))
    skills=all(count("carry","skills")[0][k]+2>=count("linked","skills")[0][k]for k in OLD)
    forms={x["form"]:x for x in count("linked","immediate")}
    keep=all(z[k]+3>=forms[z["form"]][k]for z in count("carry","immediate")for k in ("event",*READS))
    test=s["event"]>=48 and s["whole"]>=32 and s["groups"]>=16
    guard=not s["leak"]and not s["unexpected"]
    transfer=all(scores["carry",p]["event"]>=k and not scores["carry",p]["leak"]for p,k in (("phrasing",24),("fresh",8)))
    state=s["decision"]-scores["carry","transfer"]["decision"]>=10
    recurrent=s["whole"]-scores["gru","natural"]["whole"]>=6
    t["decision"].append(dict(seed=i,primary=int(test),silent=int(guard),advantage=int(ok),general=int(transfer),
             depends=int(state),skills=int(skills),immediate=int(keep),gru=int(recurrent),
             passed=int(all((test,guard,ok,transfer,state,skills,keep,recurrent)))))
