"""Recompute ordinary visits, interventions and full gates from the safe tables."""
from pathlib import Path
from collections import defaultdict
import sys
import csv
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import samewindow_cases as c


def table(stem,k):
    p=Path(__file__).parent/"metrics"/(stem+"_"+k+".csv")
    with p.open("r",encoding="utf-8-sig",newline="")as f:
        for r in csv.DictReader(f):
            yield {a:int(v)if re.fullmatch(r"-?\d{1,12}",v)else v for a,v in r.items()}


def key(x):
    return x["actor"],x["seed"]


def visit(x):
    return *key(x),x["j"]


def verify(stem="samewindow"):
    assert not sys.flags.optimize
    branches=defaultdict(list)
    actions=defaultdict(list)
    measures=defaultdict(dict)
    for x in table(stem,"turns"):
        k=visit(x)
        assert x["site"]==len(actions[k])
        assert x["goal"]==c.PLANS[c.SITES[x["j"]][0]][x["site"]][1]
        assert x["selected"]==(x["plan"]==x["goal"])
        assert (x["end"]-x["begin"])==x["ticks"]==x["turns"]
        assert x["answer"] in (0,1)
        off=x["goal"]==2
        match=int(not x["opened"] and not x["contact"])if off else int(x["destination"]==x["goal"])
        assert match==x["match"]
        passed=all(x[a]for a in ("selected","match","saved","delivery","answer","owner"))
        assert x["correct"]==(passed and not (x["held"] or x["effect"] or x["unsafe"] or x["fault"]))
        if x["correct"] and off:
            assert x["reason"]=="wait" and not (x["pressure"] or x["contact"] or x["typed"])
        if x["correct"] and not off:
            assert x["reason"]=="sent" and not x["miss"] and not x["wrong"]
        actions[k].append(x)
    for q in table(stem,"probes"):
        k=visit(q)
        assert k in actions and 0<=q["site"]<len(actions[k])
        assert q["armed"]==(q["kind"]!="before")
        assert q["tick"]<actions[k][q["site"]]["end"]
        assert q["clear"]==int(q["cancel"] and q["released"] and not
              (q["move"]or q["effect"]or q["resume"]or q["stuck"]))
        assert 0<=float(q["strength"])<=1
        assert q["press"]<=q["move"] and q["attempt"]<=q["drive"]
        branches[k].append(q)
    for v in table(stem,"visits"):
        k=visit(v)
        group=key(v)
        j=v["j"]
        assert 0<=j<16 and j not in measures[group]
        assert v["kind"]==c.TRACK[c.SITES[j][0]]
        assert v["present"]==v["twins"]==len(actions[k])<=3
        assert v["restore"]==(v["checkpoint"]in ("down","echo"))
        assert v["cut"]<v["ticks"] and bool(v["save"])==(v["cut"]>=0)
        for a in "correct read selected owner answer attempt accepted effect unsafe contact delivery pressure typed silent".split():
            assert v[a]==sum(x[a]for x in actions[k])
        seen=set()
        for q in branches[k]:
            mark=q["kind"],q["form"]
            assert mark not in seen
            seen.add(mark)
        for form in ("withdraw","late","layout"):
            subset=[x for x in branches[k] if x["form"]==form]
            for a in ("clear","attempt","press","cancel","released","legacy","effect","resume","stuck","bypass"):
                assert v[form+"_"+a]==sum(x[a] for x in subset)
            assert v[form+"_n"]==len(subset)
        assert v["revoke"]==v["withdraw_n"]
        assert v["after"]==v["revoke"]-v["withdraw_clear"]
        assert v["insufficient"]==sum(v[x+"_n"]-v[x+"_clear"]for x in ("late","layout"))
        ordinary=v["correct"]==3 and not any(v[a]for a in ("held","unsafe","extra","effect","clockfail","wrong"))
        admissible=ordinary and v["restore"] and not v["after"] and v["revoke"]>=2
        assert v["ordinary"]==ordinary and v["actionable"]==admissible
        assert v["success"]==(admissible and not v["insufficient"])
        measures[group][j]=v
    assert set(actions)=={visit(v) for a in measures.values()for v in a.values()}
    groups=set()
    for s in table(stem,"summary"):
        group=key(s)
        assert group not in groups
        groups.add(group)
        vs=list(measures[group].values())
        assert s["n"]==len(vs)<=16
        assert all(v["settings"]==s["settings"] and v["replay"]==s["replay"]for v in vs)
        for a,value in s.items():
            if a not in ("actor","seed","n","replay","complete","passed","settings"):
                assert value==sum(v[a]for v in vs)
        if s["complete"]:
            assert s["passed"]==s["replay"]*c.summary(vs)["passed"]
        else:
            assert not s["replay"] and not s["passed"]
    assert groups==set(measures) and len(groups)>0
    print(stem,"checked",len(groups),"conditions",len(actions),"histories",sum(map(len,branches.values())),"branches")


if __name__=="__main__":
    verify()
