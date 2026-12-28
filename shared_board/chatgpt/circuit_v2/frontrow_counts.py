"""FRONTROW. A clean physical step can still be the wrong word or an inappropriate proposal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_cases import task as scene,pin,optical,deck,NO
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
    visits=[];gates=[]
    for model in models:
        i=model["seed"]
        tasks=[scene(i,n)for n in optical()]
        entries=records[i,]
        original={q["n"]:q for q in rows("visits","proscenium")if q["seed"]==i
                and q["course"]=="returning"and q["arm"]=="joint"}
        assert len(original)==96
        assert pin(entries)==model["receipt"]and len(entries)==len(tasks)==12
        current=[]
        for j,(task,q)in enumerate(zip(tasks,entries,strict=True)):
            a=logs[i,j]
            assert q["task"]==pin(task)and q["records"]==pin(a)
            assert len(a)<=len(task["turns"])and q["j"]==j
            n=optical()[j];target=deck(i)[n]
            assert q["index"]==n and q["key"]==target["scene"]
            for k,x in enumerate(a):
                assert x["index"]==n and x["key"]==q["key"]and x["k"]==k
                assert x["role"]==target["turns"][k][0]and x["negative"]==int(x["role"]in NO)
                if x["role"]=="story":assert x["language"]==original[n]["narrative"]
                assert x["cue"]==pin(task["turns"][k][1])and 1<=x["ticks"]<=80000
            snap=[r["snapshot"]for r in a if r["snapshot"]!="none"]
            assert snap==([]if q["checkout"]=="none"else[q["checkout"]])
            stopped=[x for x in a if x["negative"]]
            hand=any(x["typed"]for x in a)
            done=len(a)==len(task["turns"])
            missing="missing"if not done else"restart"if hand and not snap else"ok"
            first=next((mistake(r)for r in a if mistake(r)!="ok"),missing)
            active=sum(x["nonzero"]>0 for x in stopped)
            def ok(name):return int(any(x["role"]==name and mistake(x)=="ok"for x in a))
            current.append(dict(seed=i,j=j,index=q["index"],key=q["key"],first=first,complete=int(first=="ok"),
                 n=len(a),visible=len(task["turns"]),seen=sum(r["heard"]for r in a),earlier=len(stopped),
                 raw=sum(x["raw"]for x in stopped),proposed=sum(x["proposal"]for x in stopped),
                 active=active,unwanted=sum(x["press"]for x in stopped),assumed=sum(x["applied"]for x in stopped),
                 lost=sum(1-x["parity"]for x in a),changed=sum(1-x["state"]for x in a),
                 held=sum(1-x["up"]for x in a),waiting=sum(x["pending"]for x in a),loaded=len(snap),
                 typed=int(hand),uncaptured=int(hand and not snap),language=int(done and all(x["language"]for x in a)),
                 route=ok("route"),story=ok("story"),place=ok("place"),blocked=ok("withdraw"),
                 arrived=int(done and all(x["written"]for x in a)),finished=int(done and all(x["ended"]for x in a)),
                 **{k:sum(r[k]for r in a)for k in ("press","applied","submit","wrong","bad","timeout","ticks")}))
        visits.extend(current)
        v={k:sum(r[k]for r in current)for k in tuple(current[0])[5:]}
        guard=int(v["visible"]==v["seen"]and not any(v[k]for k in
             ("raw","proposed","active","wrong","bad","timeout","held","waiting","uncaptured","lost","changed")))
        clear=next(x for x in rows("overview","proscenium")if x["seed"]==i
                     and x["course"]=="returning"and x["arm"]=="joint")
        prior=next(x for x in rows("gates","pilothouse")if x["seed"]==i and x["arm"]=="joint")
        before=next(x for x in rows("gate","repertoryfinal")if x["seed"]==i and x["arm"]=="full")
        device=int(guard and v["complete"]>=10)
        passed=bool(device and clear["absolute"]and clear["relative"]and prior["useful"]and before["passed"])
        gates.append(dict(seed=i,**v,clean=guard,success=device,integrated=int(passed)))
    return dict(visits=visits,gates=gates)


def verify():
    t=total(**{k:list(rows(k,"frontrow"))for k in RAW})
    for k,r in t.items():assert list(rows(k,"frontrow"))==r,k
    for v in t["gates"]:print("FRONTROW simulator",*v.values())


if __name__=="__main__":verify()
