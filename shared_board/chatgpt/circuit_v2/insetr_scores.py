"""INSETR. Verify all five conditions. Never export text, display light, or private state."""
from pathlib import Path
import sys
import math
from collections import defaultdict

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from longview_scores import SheetAlphabet,ALPHABET
from inset_scores import ROOT,get,unpack,filter_results,mistakes
from inset_fit import digest,signature,check_load,STEPS,ARMS,BODIES
from insetr_fit import config,folder,seals,parent,setup,restore,address
from insetr_cases import CONDITIONS,PAIRS
from insetr_screen import conclusions
from insetr_exam import settings,coverage,next_lines,MODES,VIEWS,EVENTS,LENGTH,CAP


def measure(t,key,current):
    summary=conclusions(current)
    for kind,fields in summary["summary"].items():
        for label in ("earlier","later"):
            t["summary"].append(dict(**key,policy=kind,panel=label,**fields[label]))
        u=fields["contrast"]
        t["contrast"].append(dict(**key,policy=kind,passed_all=u["all_forms"],wrong_use=u["false_use"]))
        for row in u["by_form"]:
            t["wording"].append(dict(**key,policy=kind,**row))
    t["result"].append(dict(**key,**summary["verdict"]))
    return summary


def evidence(t,a,i,codec,port,fixed):
    p=folder(ROOT,a,i)
    if not (p/"settings.json").exists():
        return
    key=dict(arm=a,seed=i)
    cfg=get(p/"settings.json")
    prev=parent.folder(ROOT,a,i)
    original=get(prev/"settings.json")
    parameters=dict(sha256=original["parent"],count=original["total"]-original["weights"])
    assert cfg==config(ROOT,a,i,parameters,fixed)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("material","code")},
          **{"code_"+k:v for k,v in cfg["code"].items()},**{"file_"+k:v for k,v in fixed.items() if k!="training"},**{"data_"+k:v for k,v in fixed["training"].items()}))
    hashes={}
    tests={}
    for version in CONDITIONS:
        sub,k=address(ROOT,a,i,version)
        if not (sub/"settings.json").exists():
            continue
        params=get(sub/"settings.json")
        if version!="old":
            assert params==setup(cfg,original,version)
        path=sub/(k+".json")
        if not path.exists():
            continue
        m=get(path)
        assert m["settings"]==signature(params)
        assert m["arm"]==k and m["proof"]["n"]==10*params["batch"] and m["replay"]
        assert m["proof"]["target_step"]==110
        assert all(math.isfinite(u) for u in m["proof"]["losses"])
        check_load(sub/(k+"0100.pt"),m["early"],params,k,100)
        restore(ROOT,a,i,version)
        weights=m["stats"]
        assert [u["step"] for u in weights]==sorted([1,2,10,100,110,*range(64,STEPS+1,64)])
        assert weights[-1]["weights"]==m["weights"]
        for u in weights:
            assert all(math.isfinite(v) for code,v in u.items() if code!="weights")
            t["steps"].append(dict(**key,version=version,**u))
        entry=digest(path)
        t["fits"].append(dict(**key,version=version,n=STEPS,seconds=m["seconds"],restart=1,
                        before=weights[0]["loss"],after=weights[-1]["loss"],checkpoint=m["checkpoint"],
                        early=m["early"],weights=m["weights"],proof=signature(m["proof"]),receipt=digest(path)))
        test=p/(version+".json")
        if not test.exists():
            continue
        data=get(test)
        assert data["settings"]==signature(cfg) and data["parity"]==15 and data["training"]==entry
        measures=data["data"]
        assert set(measures)=={"earlier","later","crossed"}
        if version=="old" and (prev/"exam"/"screen.json").exists():
            assert get(prev/"exam"/"screen.json")["screen"]["real"]==measures["earlier"]
        for label,block in measures.items():
            arm0=dict(**key,version=version,panel=label)
            if label=="crossed":
                for which,view in block.items():
                    for r in view["rows"]:
                        t["crossed"].append(dict(**arm0,prompt=int(which),**r))
            else:
                assert len(block["rows"])==10*PAIRS
                for typename,group in block.items():
                    for r in group:
                        t["electrical_"+typename].append(dict(**arm0,**r))
                mistakes(t,dict(**key,panel=label),version,block)
        tests[version]=measures
        hashes[version]=digest(test)
        t["controls"].append(dict(**key,version=version,cases=15,test=hashes[version]))
    if not (p/"result.json").exists():
        return
    summary=measure(t,key,tests)
    release=get(p/"result.json")
    assert release==dict(version=signature(cfg),records=hashes,**summary)
    out=p/"exam"
    if not (out/"settings.json").exists():
        return
    assert get(out/"settings.json")==settings(ROOT,a,i)
    stamp=digest(out/"settings.json")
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
    assert questions["setup"]==stamp and questions["screen"]==digest(p/"result.json")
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
    assert extra["real_blank"]==extra["swapped_blank"]==get(prev/"exam"/"next_real_blank.private")
    assert final["setup"]==stamp and final["questions"]==digest(out/"questions.json")
    assert len(extra)==len(final["continuation"])==6
    more=next_lines(extra,prior["rows"])
    assert all(final[k]==v for k,v in more.items())
    filter_results(t,key,more)
    t["decision"].append(dict(**key,exam=stamp,completed=digest(out/"result.json"),short=len(active)*48,
               sentences=len(extra)*12,screen=release["verdict"]["passed"],reading=observed["verdict"][0]["passed"],
               continuation=more["more"][0]["passed"]))

def emit():
    if not any(ROOT.glob("v2insetr*/settings.json")):
        return
    from tokenizers import Tokenizer
    path=ROOT/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    port=SheetAlphabet(path)
    codec=Tokenizer.from_file(str(path))
    t=defaultdict(list)
    fixed=seals()
    for i in range(1,4):
        for a in BODIES:
            evidence(t,a,i,codec,port,fixed)
    print("INSETR",len(t["fits"]),len(t["result"]),len(t["verdict"]),len(t["decision"]))
    for k,rows in t.items():
        for j in range(0,len(rows),1140):
            report.output("insetr_"+k+"_%02d.csv"%(1+j//1140),rows[j:j+1140])


if __name__=="__main__":
    emit()
