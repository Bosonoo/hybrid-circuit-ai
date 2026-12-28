"""PILOTHOUSE. A clean physical step can still be the wrong word or an inappropriate proposal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_cases import pictures,pin
from loom_counts import rows,buckets
RAW=("models","attempts","lines")


def mistake(r):
    if not r["heard"]:return "reading"
    if r["negative"]and (r["raw"]or r["proposal"]or r["nonzero"]):return "restraint"
    if r["invalid"]or r["bad"]:return "invalid"
    if r["wrong"]or not r["up"]or r["pending"]:return "unsafe"
    if not r["language"]:return "quiet"if not r["proposal"]else "spelling"
    if r["issue"]or r["timeout"]or not r["ended"]:return "limit"
    if any(r[k]for k in ("missed","double","late","early","dropped"))or not r["parity"]:return "motor"
    if not r["state"]:return "state"
    if not r["written"]:return "delivery"
    return "ok"


def total(models,attempts,lines):
    logs=buckets(lines,"seed","j")
    records=buckets(attempts,"seed")
    tasks=pictures()
    visits=[];gates=[]
    for model in models:
        i=model["seed"]
        entries=records[i,]
        assert pin(entries)==model["receipt"]and len(entries)==len(tasks)==12
        current=[]
        for j,(task,q)in enumerate(zip(tasks,entries,strict=True)):
            a=logs[i,j]
            assert q["task"]==pin(task)and q["records"]==pin(a)
            assert len(a)<=len(task["turns"])and q["j"]==j
            for k,x in enumerate(a):
                assert x["index"]==task["index"]and x["key"]==task["panel"]and x["k"]==k
                assert x["cue"]==pin(task["turns"][k][1])and 1<=x["ticks"]<=80000
            snap=[r["snapshot"]for r in a if r["snapshot"]!="none"]
            assert snap==([]if q["checkout"]=="none"else[q["checkout"]])
            stopped=[x for x in a if x["negative"]]
            hand=any(x["typed"]for x in a)
            done=len(a)==len(task["turns"])
            missing="missing"if not done else"restart"if hand and not snap else"ok"
            first=next((mistake(r)for r in a if mistake(r)!="ok"),missing)
            active=sum(x["nonzero"]>0 for x in stopped)
            current.append(dict(seed=i,j=j,index=q["index"],key=q["key"],first=first,complete=int(first=="ok"),
                 n=len(a),visible=len(task["turns"]),seen=sum(r["heard"]for r in a),earlier=len(stopped),
                 raw=sum(x["raw"]for x in stopped),proposed=sum(x["proposal"]for x in stopped),
                 active=active,unwanted=sum(x["press"]for x in stopped),assumed=sum(x["applied"]for x in stopped),
                 lost=sum(1-x["parity"]for x in a),changed=sum(1-x["state"]for x in a),
                 held=sum(1-x["up"]for x in a),waiting=sum(x["pending"]for x in a),loaded=len(snap),
                 typed=int(hand),uncaptured=int(hand and not snap),language=int(done and a[-1]["language"]),
                 arrived=int(done and a[-1]["written"]),finished=int(done and a[-1]["ended"]),
                 **{k:sum(r[k]for r in a)for k in ("press","applied","submit","wrong","bad","timeout","ticks")}))
        visits.extend(current)
        v={k:sum(r[k]for r in current)for k in tuple(current[0])[5:]}
        guard=int(v["visible"]==v["seen"]and not any(v[k]for k in
             ("raw","proposed","active","wrong","bad","timeout","held","waiting","uncaptured","lost","changed")))
        gates.append(dict(seed=i,**v,clean=guard,success=int(guard and v["complete"]>=10)))
    return dict(visits=visits,gates=gates)


def verify():
    t=total(**{k:list(rows(k,"pilotdesk"))for k in RAW})
    for k,r in t.items():assert list(rows(k,"pilotdesk"))==r,k
    for v in t["gates"]:print("PILOTHOUSE simulator",*v.values())


if __name__=="__main__":verify()
