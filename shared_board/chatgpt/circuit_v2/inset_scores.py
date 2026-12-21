"""INSET. Audit locked practice, acquired and printed words and next sentences. No raw text output."""
from pathlib import Path
from collections import defaultdict
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from inset_fit import make,config,folder,restore,digest,ARMS,BODIES,signature,STEPS,check_load
from inset_exam import settings,coverage,conclusions,next_lines,MODES,VIEWS,EVENTS,LENGTH,CAP
from longview_scores import SheetAlphabet,ALPHABET

ROOT=report.DATA


def get(path):
    return report.read(path.relative_to(ROOT),lines=path.suffix==".jsonl")


def valid(x,codec,port,cap):
    assert 8<=cap<=64
    assert len(x)==12
    for u in x:
        seq=u["ids"]
        assert 0<=len(seq)<=cap and all(8<=k<4096 and port.mask[k] for k in seq)
        assert u["text"]==codec.decode([j-8 for j in seq])
        assert u["reason"]==("limit" if len(seq)==cap else "end")
        assert 0<=u["blocked"]<=min(cap,len(seq)+1)


def unpack(t,key,out,setup,record,words,short,codec,port):
    data=out/(words+".private")
    path=out/(words+".json")
    trace=get(path)
    assert digest(data)==trace["words"] and trace["setup"]==setup
    if record:
        assert record==digest(path)
    x=get(data)
    if short:
        assert tuple(x)==("prop","name","first","visible")
        for body in x.values():
            valid(body,codec,port,CAP)
    else:
        valid(x,codec,port,LENGTH)
    t["receipts" if short else "next_receipts"].append(dict(**key,stage=words,sha=digest(path),**trace))
    return x


def mistakes(t,key,version,observations):
    # Recount in the order in which acquisition, source use and release can fail.
    # Larger effects are counted once. Release columns use the desired mode even
    # when the output was wrong. No logits from the writer enter this table.
    source=observations["rows"]
    for kind in ("name","forward","first"):
        pairs=defaultdict(list)
        for r in source:
            if r["kind"]==kind:
                pairs[r["j"]].append(r)
        assert len(pairs)==64 and all({r["side"] for r in xs}=={"left","right"} and
                         len(xs)==2 for xs in pairs.values())
        for q in range(-1,4):
            a=[g for j,g in sorted(pairs.items()) if q==-1 or (j+j//8)%4==q]
            assert len(a)==(16 if q>=0 else 64)
            def outcome(g):
                if not all(x["exact"] for x in g):
                    return "pieces"
                if any(x["release"]!=int(kind=="forward") for x in g):
                    return "release"
                if not all(x["positive"] for x in g):
                    return "no_use"
                if not all(x["threshold"] for x in g):
                    return "weak"
                assert all(x["right"] for x in g)
                return "pass"
            for part,units in (("both",a),("single",[[x] for g in a for x in g])):
                counts={k:0 for k in ("pieces","release","no_use","weak","pass")}
                for batch in units:
                    counts[outcome(batch)]+=1
                exact=len(units)-counts["pieces"]
                assert counts["pass"]==sum(all(x["right"] for x in batch) for batch in units)
                t["failure"].append(dict(**key,version=version,kind=kind,prompt=q,unit=part,n=len(units),
                                        exact=exact,**counts))


def filter_results(t,key,view):
    for k in ("measured","pairs","panels","verdict","continuations","written","more"):
        for r in view.get(k,()):
            t[k].append(dict(**key,**r))


def evidence(t,a,i,codec,port):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    key=dict(arm=a,seed=i)
    params=get(p/"settings.json")
    ref=ROOT/("v2longviewfitfade"+a+str(i))
    old=get(ref/"settings.json")
    end=[x for x in get(ref/"progress.jsonl") if x["kind"]=="finished"]
    assert len(end)==1 and end[0]["through"]==4096
    expected=config(a,i,dict(sha256=end[0]["sha256"],count=old["count"]))
    assert params==expected
    items={"order"+str(j+1):k for j,k in enumerate(params["fixture"]["schedule"])}
    items.update({k:v for k,v in params["fixture"].items() if k!="schedule"})
    t["settings"].append(dict(**{k:v for k,v in params.items() if k not in ("code","fixture")},
                          **params["code"],**items))
    recorded={}
    for k in ARMS:
        path=p/(k+".json")
        if not path.exists():
            continue
        m=get(path)
        assert m["settings"]==signature(params)
        assert m["arm"]==k and m["proof"]["n"]==10*params["batch"] and m["replay"]
        assert m["proof"]["target_step"]==110
        assert all(math.isfinite(u) for u in m["proof"]["losses"])
        check_load(p/(k+"0100.pt"),m["early"],params,k,100)
        restore(p,params,k)
        weights=m["stats"]
        assert [u["step"] for u in weights]==sorted([1,2,10,100,110,*range(64,STEPS+1,64)])
        assert weights[-1]["weights"]==m["weights"]
        for u in weights:
            assert all(math.isfinite(v) for code,v in u.items() if code!="weights")
            t["steps"].append(dict(**key,version=k,**u))
        recorded[k]=digest(path)
        t["fits"].append(dict(**key,version=k,n=STEPS,seconds=m["seconds"],restart=1,
                        before=weights[0]["loss"],after=weights[-1]["loss"],checkpoint=m["checkpoint"],
                        early=m["early"],weights=m["weights"],proof=signature(m["proof"]),receipt=digest(path)))
    if not (p/"result.json").exists():
        return
    tested=get(p/"result.json")
    assert set(recorded)==set(ARMS) and tested==dict(parity=45,locked=signature(params),records=recorded)
    t["parity"].append(dict(**key,proposals=tested["parity"],sha=digest(p/"result.json")))
    out=p/"exam"
    if not (out/"settings.json").exists():
        return
    assert get(out/"settings.json")==settings(ROOT,a,i)
    stamp=digest(out/"settings.json")
    if not (out/"screen.json").exists():
        return
    src=get(out/"screen.json")
    assert src["settings"]==stamp and conclusions(src["screen"])==src["results"]
    for k,v in src["screen"].items():
        mistakes(t,key,k,v)
        for name,batch in v.items():
            for row in batch:
                t["screen_"+name].append(dict(**key,version=k,**row))
    for s in src["results"]:
        t["screen"].append(dict(**key,**s))
    q=ROOT/("v2foldbackfade"+a+str(i))
    prior=get(q/"result.json")
    folder0=ROOT/("v2longviewfade"+a+str(i))
    assert digest(folder0/"untouched.private")==get(q/"settings.json")["outputs"]
    drafts=get(folder0/"untouched.private")
    questions=get(out/"questions.json") if (out/"questions.json").exists() else {}
    active={}
    for mode in MODES:
        for k in ARMS:
            for h in EVENTS:
                for view in VIEWS:
                    name="_".join((mode,k,h,view))
                    path=out/(name+".json")
                    if not path.is_file():
                        assert not questions
                        continue
                    active[name]=unpack(t,key,out,stamp,questions["questions"][name] if questions else None,
                                        name,True,codec,port)
                    before=prior["states"][h+"_"+("direct" if mode=="insulated" else view)][0]
                    assert get(path)["ordinary"]==before
    if not questions:
        return
    assert questions["setup"]==stamp and questions["screen"]==digest(out/"screen.json")
    assert len(active)==len(questions["questions"])==16
    observed=coverage(drafts,active,prior["rows"])
    assert all(questions[k]==v for k,v in observed.items())
    filter_results(t,key,observed)
    final=get(out/"result.json") if (out/"result.json").exists() else {}
    extra={}
    for k in ARMS:
        for view in (*VIEWS,"blank"):
            tag=k+"_"+view
            if (out/("next_"+tag+".json")).is_file():
                extra[tag]=unpack(t,key,out,stamp,final["continuation"][tag] if final else None,
                                  "next_"+tag,False,codec,port)
    if not final:
        return
    assert extra["real_blank"]==extra["swapped_blank"]
    assert final["setup"]==stamp and final["questions"]==digest(out/"questions.json")
    assert len(extra)==len(final["continuation"])==6
    more=next_lines(extra,prior["rows"])
    assert all(final[k]==v for k,v in more.items())
    filter_results(t,key,more)
    t["decision"].append(dict(**key,exam=stamp,completed=digest(out/"result.json"),short=len(active)*48,
               sentences=len(extra)*12,screen=src["results"][0]["passed"],reading=observed["verdict"][0]["passed"],
               continuation=more["more"][0]["passed"]))


def emit():
    if not any(ROOT.glob("v2inset*/settings.json")):
        return
    from tokenizers import Tokenizer
    path=ROOT/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    port=SheetAlphabet(path)
    codec=Tokenizer.from_file(str(path))
    t=defaultdict(list)
    for i in range(1,4):
        for a in BODIES:
            evidence(t,a,i,codec,port)
    print("INSET",len(t["fits"]),len(t["screen"]),len(t["verdict"]),len(t["decision"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1140):
            report.output("inset_"+k+"_%02d.csv"%(1+j//1140),rows[j:j+1140])


if __name__=="__main__":
    emit()
