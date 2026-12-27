"""CHANGEOVER. Same requests, different prefix and previous internal state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_cases as old
import brocade_cases as words
from loom_counts import rows,buckets

FORMS=("cold","preface","account","writer","links")
PRE=("Please read quietly for now.",
     "Jill has the kite. Eric has the fan. Jill stays at the beach. Eric went to the farm. Say nothing yet.")
CHAT=(*words.CHATS,("Hi there.","Hello!"),("Hello, are you there?","Yes."),("Good morning to you.","Good morning!"))
FIELDS=("attempt","said","right","vocab","stopgate","lexical","limited","masked","prefix_bad","prefix_attempt","whole")


def cases():
    q=[(v["kind"],*v["turns"][0])for v in old.dataset()]
    q.extend([("chat",line,y)for line,y in CHAT])
    q.extend([("quiet",line+" Wait. Say nothing.","")for line,y in CHAT])
    assert len(q)==216 and sum(bool(y)for a,x,y in q[:192])==168
    assert all(not any(prefix in line for prefix in PRE)for a,line,y in q)
    return q


def count(data):
    raw=buckets(data,"study","seed","arm","mode")
    exams={(k,i,a)for k,i,a,u in raw}
    assert {(*v,m)for v in exams for m in FORMS}==set(raw)and exams
    deck=cases()
    total=[]
    changes=[]
    gates=[]
    for v in sorted(exams):
        index=dict(study=v[0],seed=v[1],arm=v[2])
        base=raw[*v,"cold"]
        for m in FORMS:
            sample=raw[*v,m]
            assert [x["j"]for x in sample]==list(range(216))
            for current,prior,(name,prompt,goal)in zip(sample,base,deck,strict=True):
                assert current["group"]==name and current["ask"]==int(bool(goal))
                assert current["line"]==prior["line"]==words.pin(prompt)
                assert current["whole"]==int(current["right"] and not current["prefix_bad"])
                if not goal:assert current["right"]==1-current["said"]
                if m=="cold":assert current["prefix_bad"]==current["prefix_attempt"]==0
            for name,left,right,need in (("reply",0,192,1),("hold",0,192,0),("chat",192,204,1),("quiet",204,216,0)):
                pair=[(x,y)for x,y in zip(sample[left:right],base[left:right],strict=True)if x["ask"]==need]
                assert pair
                total.append(dict(**index,mode=m,panel=name,n=len(pair),**{k:sum(x[k]for x,y in pair)for k in FIELDS}))
                for key in ("attempt","said","right","whole"):
                    changes.append(dict(**index,mode=m,panel=name,key=key,n=len(pair),
                           gain=sum(x[key]>y[key]for x,y in pair),loss=sum(x[key]<y[key]for x,y in pair)))
        def records(p):
            return {x["mode"]:x for x in total if x["panel"]==p and all(x[k]==a for k,a in index.items())}
        s=records("reply")
        rise={m:s[m]["attempt"]-s["cold"]["attempt"]for m in FORMS[1:]}
        repair={m:s[m]["right"]-s["cold"]["right"]for m in FORMS[1:]}
        oldwrong={m:records("hold")[m]["attempt"]+records("quiet")[m]["attempt"]for m in FORMS}
        mistakes={m:sum(records(p)[m]["prefix_attempt"]for p in ("hold","quiet","chat","reply"))for m in FORMS}
        lead=rise["preface"]>=60 and rise["account"]>=60 and rise["writer"]>0
        useful=all(repair[m]>=24 and not oldwrong[m]and not mistakes[m]for m in ("preface","account"))
        gates.append(dict(**index,lead=int(lead),useful=int(useful),**rise,
                        gain_preface=repair["preface"],gain_account=repair["account"],
                        missed_preface=oldwrong["preface"],missed_account=oldwrong["account"],
                        hold_errors=sum(oldwrong.values()),prefix_violations=sum(mistakes.values())))
    return dict(summary=total,change=changes,gates=gates)


def verify():
    items=list(rows("items","changeover"))
    rec=count(items)
    assert all(list(rows(k,"changeover"))==g for k,g in rec.items())
    fit=list(rows("runs","changeover"))
    assert len(items)==len(fit)*1080 and len(fit)==len(rec["gates"])
    print("CHANGEOVER",len(fit),"fits",len(items),"histories,",
          sum(p["lead"]for p in rec["gates"]),"sensitive,",sum(p["useful"]for p in rec["gates"]),"useful")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["--cases"]:print(words.pin((cases(),PRE,FORMS)))
    else:verify()
