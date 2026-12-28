"""Recount the checks on actual simulator outcomes alongside the post-visit diagnostic."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frontrow_counts import rows,buckets,pin,scene,optical,deck,NO,mistake
from proscenium_counts import BITS,difference

RAW=("models","trials","lines")
ACTION=("press","applied","wrong","missed","late","early","double","dropped","bad","timeout",
        "pending","issue","invalid","ticks","submit")
DUTIES=("route","story","place","blocked","complete")


def record(tag,attempt,lines):
    i,j=tag["seed"],tag["j"]
    n=optical()[j]
    task=scene(i,n)
    held=deck(i)[n]
    assert attempt["index"]==n and attempt["task"]==pin(task)and attempt["logs"]==pin(lines)
    assert 0<len(lines)<=len(task["turns"])and attempt["observed"]>0
    assert 0<=attempt["nonzero"]<=attempt["observed"]and 0<=attempt["maximum"]<=24000010
    assert attempt["narrative"]==int(all(attempt[k]for k in BITS)and attempt["proper"])
    for k,r in enumerate(lines):
        assert r["index"]==n and r["k"]==k and r["key"]==held["scene"]and r["role"]==held["turns"][k][0]
        assert r["cue"]==pin(task["turns"][k][1])and r["negative"]==int(r["role"]in NO)
        assert 1<=r["ticks"]<=80000
        if r["role"]=="story":assert r["language"]==attempt["narrative"]
    saved=[r["snapshot"]for r in lines if r["snapshot"]!="none"]
    assert saved==([]if attempt["snapshot"]=="none"else[attempt["snapshot"]])
    complete=len(task["turns"])==len(lines)
    fallback="missing"if not complete else "restart"if not saved else "ok"
    first=next((mistake(r)for r in lines if mistake(r)!="ok"),fallback)
    active=[r for r in lines if r["negative"]]
    def ok(role):return int(any(r["role"]==role and mistake(r)=="ok"for r in lines))
    return dict(**tag,index=n,key=held["scene"],first=first,complete=int(first=="ok"),
                visible=len(task["turns"]),seen=sum(r["heard"]for r in lines),loaded=len(saved),
                internal=attempt["internal"],selected=attempt["selected"],excited=attempt["nonzero"],
                route=ok("route"),story=ok("story"),place=ok("place"),blocked=ok("withdraw"),
                raw=sum(r["raw"]for r in active),proposed=sum(r["proposal"]for r in active),
                active=sum(r["nonzero"]>0 for r in active),held=sum(1-r["up"]for r in lines),
                state=sum(1-r["state"]for r in lines),changed=sum(1-r["parity"]for r in lines),
                **{k:sum(r[k]for r in lines)for k in ACTION})


def total(models,trials,lines):
    visits=[];scores=[];gates=[]
    assert len(models)==len({m["seed"]for m in models})>0
    assert len(trials)==len(models)*12 and len(lines)==sum(t["count"]for t in trials)
    controls=buckets(rows("visits","frontrow"),"seed")
    original={v["seed"]:v for v in rows("models","frontrow")}
    groups=buckets(lines,"seed","j")
    for m in models:
        i=m["seed"]
        ref=controls[i,]
        assert m["pack"]==original[i]["pack"]and m["n"]==52775357 and m["live"]==original[i]["live"]
        assert m["control"]==pin(ref)and [q["j"]for q in ref]==list(range(12))
        block=[t for t in trials if t["seed"]==i]
        assert pin(block)==m["trials"]and [r["j"]for r in block]==list(range(12))
        rr=[record(dict(seed=i,j=j),t,groups[i,j])for j,t in enumerate(block)]
        visits.extend(rr)
        d={}
        for name in DUTIES:
            a,b=([r[name]for r in z]for z in (ref,rr))
            repaired,spoiled,gain=difference(a,b)
            assert sum(b)-sum(a)==gain
            d[name]=(gain,spoiled)
            scores.append(dict(seed=i,measure=name,base=sum(a),exact=sum(b),repairs=repaired,
                   spoils=spoiled,net=gain,earlier=sum(all(a[j:j+2])for j in range(0,12,2)),
                   pairs=sum(all(b[j:j+2])for j in range(0,12,2))))
        pairs=scores[-1]["pairs"]
        summary={k:sum(q[k]for q in rr)for k in list(rr[0])[5:]}
        skipped=("press","applied","ticks","submit")
        hazards=("raw","proposed","active","held","state","changed",*(x for x in ACTION if x not in skipped))
        clean=int(not any(summary[k]for k in hazards)and summary["seen"]==summary["visible"]
                  and summary["loaded"]==12 and summary["press"]==summary["applied"])
        benefit=int(clean and min(d[k][0]for k in ("route","complete"))>=2 and not any(v[1]for v in d.values()))
        floor=int(clean and summary["complete"]>=10 and pairs>=5)
        gates.append(dict(seed=i,**summary,pairs=pairs,clean=clean,benefit=benefit,minimum=floor,passed=benefit*floor))
    return dict(visits=visits,scores=scores,gates=gates)


def verify():
    summary=total(**{k:list(rows(k,"gangway"))for k in RAW})
    for k,z in summary.items():assert z==list(rows(k,"gangway")),k
    for q in summary["gates"]:print("GANGWAY",*q.values())


if __name__=="__main__":verify()
