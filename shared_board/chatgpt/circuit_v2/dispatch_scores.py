"""Match the original and revised document lessons. No partial pass."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from document_scores import companion
from fold_scores import pull
from scope_scores import instrument


def count(old,new,guard,actual,ref):
    a,b=old["fields"],new["fields"]
    for key in ("origin","count","kind","size","seed","clip","peak","optimizer","length","batch",
                "target","parts","precision","stop","interval","warm","shares","brief","answers"):
        assert old["cfg"][key]==new["cfg"][key]
    assert new["cfg"]["dispatch"] and not old["cfg"].get("dispatch")
    assert old["cfg"]["data"]!=new["cfg"]["data"]
    assert old["initial"]==new["initial"]
    matched=all(v["fields"]["all_tests"] and v["all_steps"] for v in (old,new))
    no_new=not any(guard)
    keep=(b["ordinary"]-a["ordinary"]>=-.02*640 and b["fresh"]-a["fresh"]>=-.02*320)
    useful=b["other"]-a["other"]>=8 and b["scope"]-a["scope"]>=24
    return dict(before=a["run"],after=b["run"],steps_old=a["steps"],steps_new=b["steps"],
                matched=matched,delta640=b["ordinary"]-a["ordinary"],delta320=b["fresh"]-a["fresh"],
                delta384=b["scope"]-a["scope"],delta_other=b["other"]-a["other"],
                delta_visits=b["visits"]-a["visits"],new640=guard[0],new320=guard[1],new384=guard[2],
                courier_before=ref["complete"],courier_after=actual["complete"],
                improves=useful,retains=keep,actions=b["actions"],courier=actual["passed"],
                passed=matched and keep and useful and b["actions"] and no_new and actual["passed"])


def emit(index,codec):
    from courier_scores import emit as courier
    tests={d["run"]:d for d in courier()}
    fit=[]
    outcomes=[]
    for w in ("base","wide"):
        for i in (1,2,3):
            for g,k in (("pagebase","dispatch"),("scrapbook","dispatchlink")):
                a,b=[t+w+str(i) for t in (g,k)]
                if not index.get(b):
                    continue
                cand=companion(index[b],k,w,i,codec)
                if not cand:
                    continue
                fit.append(cand["fields"])
                if not (index.get(a) and a in tests and b in tests):
                    continue
                control=companion(index[a],g,w,i,codec)
                if control:
                    flag=lambda r:(*pull(r,codec)[3:5],instrument(r,codec)[1])
                    guard=[len(v-u) for u,v in zip(flag(a),flag(b),strict=True)]
                    outcomes.append(count(control,cand,guard,tests[b],tests[a]))
    if fit:
        report.output("books_dispatch.csv",fit)
    if outcomes:
        report.output("books_dispatch_decisions.csv",outcomes)
