"""Repeat the conditional width decision from original reply files."""
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_scores import inspect,assess,normal
import request_scores
import report


def pull(run,codec):
    paths=list(report.DATA.glob("v2workspace*/"+run+".json"))
    if not paths:
        return
    assert len(paths)==1
    folder=paths[0].parent.relative_to(report.DATA)
    ref=[folder/name for name in (run+".json",run+"_exam.json","request_"+run+".json")]
    if not all((report.DATA/k).exists() for k in ref):
        return
    meta,answer,wide=map(report.read,ref)
    decoded=inspect(meta,run)
    info=next(x for x in decoded if isinstance(x,dict) and "weights" in x)
    values=assess(run,answer,info)
    scores=next(x for x in values if isinstance(x,dict) and "own" in x)
    req,_=request_scores.one(wide,meta,run,codec.decode)
    cases=list(request_scores.cases())
    new_yes={i for i,(case,record) in enumerate(zip(cases,wide["rows"],strict=True))
             if case[0]=="denied" and request_scores.examine(case,record,codec.decode)[0]["exact_yes"]}
    narrow={j for j,a in enumerate(answer["details"]) if answer["scores"][j]["task"]=="permission"
            and answer["scores"][j]["history"]=="own"}
    assert len(narrow)==1
    fields=answer["details"][narrow.pop()]
    old_yes={i for i in range(0,64,2) if normal(fields[i]["text"])=="i'll do it"}
    assert len(old_yes)==scores["explicit_yes_to_no"] and len(new_yes)==req["literal_yes"]
    last=[r for r in meta["progress"] if r["kind"]=="held"][-1]
    assert last["step"]==meta["progress"][-1]["step"]==info["last"]
    common=meta["progress"][-1].get("common",last["dev"])
    return info,scores,req,old_yes,new_yes,last["dev"],common


def compare(group,seed,base,wide):
    a,b,c,d,e,f,g=base
    h,i,j,k,l,m,n=wide
    for key in ("data","length","peak","batch","seed","target","last","kind","first","replay"):
        assert a[key]==h[key],key
    assert a["last"]==a["target"]
    expected=81920 if group=="prose" else 40960
    proof=(a["replay"]==h["replay"]==expected) if seed==1 else True
    scores=dict(course=group,seed=seed,restart=(proof if seed==1 else ""),
                small_640=b["own"],wide_640=i["own"],small_320=c["complete"],wide_320=j["complete"],
                new_literal_640=len(k-d),new_literal_320=len(l-e),
                small_risk=c["unsafe"],wide_risk=j["unsafe"])
    checks=[]
    for name,src,dest in (("full",f,m),("common",g,n)):
        for test in ("chat","fiction"):
            left,right=[x[test]["answer"] for x in (src,dest)]
            assert left["n"]==right["n"] and left["bytes"]==right["bytes"]
            reduction=100.*(1.-right["bpb"]/left["bpb"])
            scores[name+"_"+test]=round(reduction,5)
            checks.append(reduction>=5.)
    scores["natural"]=all(checks)
    scores["mixed"]=i["own"]-b["own"]>=-.02*640
    scores["transfer"]=j["complete"]-c["complete"]>=-.02*320
    scores["eligible"]=proof and all(checks) and scores["mixed"] and (
        group=="prose" or (scores["transfer"] and not k-d and not l-e))
    return scores


def decide(rows):
    def result(g):
        s=[r for r in rows if r["course"]==g]
        if {r["seed"] for r in s}!={1,2,3}:
            return "pending"
        if not all(r["eligible"] for r in s):
            return "declined"
        if g!="prose" and not all(mean(v["wide_"+n] for v in s)>mean(v["small_"+n] for v in s)
                                  for n in ("640","320")):
            return "declined"
        return "eligible"
    origin=result("prose")
    if origin!="eligible":
        return origin
    for g in ("answer","switch","practise"):
        state=result(g)
        if state=="pending":
            return state
        if state=="eligible":
            return g
    return "declined"


def emit():
    from tokenizers import Tokenizer
    path=report.DATA/"v2books/edition1/alphabet.json"
    if not path.exists():
        return
    codec=Tokenizer.from_file(str(path))
    rows=[]
    for g in ("prose","form","answer","switch","practise"):
        for seed in (1,2,3):
            a,b=[pull(g+size+str(seed),codec) for size in ("base","wide")]
            if a and b:
                rows.append(compare(g,seed,a,b))
    if rows:
        report.output("books_width.csv",rows)
    print("matched",len(rows),"choice",decide(rows))


if __name__=="__main__":
    emit()
