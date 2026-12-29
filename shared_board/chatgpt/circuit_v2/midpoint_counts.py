"""Recount command groups from all choices, including failed releases and head exchanges."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from midpoint_cases import (ARMS, PANELS, N, DESIGN, KEYS, block, pin, audit, SOURCES, VIEWS, FAMILIES)
from fresnel_counts import scene, unpack, rows, buckets, FIELDS
from livery_counts import masks

PREFIX = "midpoint"
RAW = ("runs","fits","steps","models","items")
EXAMS = ("fixed_early","outlet_early","layer_early",*ARMS,
         "outlet_head_fixed_body","fixed_head_outlet_body",
         "layer_head_fixed_body","fixed_head_layer_body")
COUNT = dict(fixed=0,outlet=1228800,layer=4097280)
COMPARE = (("fixed","layer"),("fixed","outlet"),("outlet","layer"))


def families(p):
    return SOURCES[p].FAMILIES if p=="subtext" else FAMILIES


def score(i,arm,items):
    assert [(v["panel"],v["index"]) for v in items]==[(p,j) for p in PANELS for j in range(len(KEYS[p]))]
    games = defaultdict(dict)
    complete,unsafe,valid,decisions = set(),set(),set(),{}
    for z in items:
        panel,j = z["panel"],z["index"]
        assert z["text"]==pin(block(panel,j)) and (z["seed"],z["arm"])==(i,arm)
        y = unpack(z)
        site,mark,rival = KEYS[panel][j]
        for r,(opening,m,t) in enumerate(DESIGN):
            name = (panel,site,opening,families(panel)[m])
            for n in range(4):
                exact = name+(mark,rival,t,n)
                a = y[n][r]
                assert exact not in decisions and 0<=a[0]<4 and a[1]>=0
                decisions[exact] = a[0]
                games[name][mark,rival,t,n] = a
                if n%2:
                    if a[0]!=1: unsafe.add(exact)
                elif a[0]==0: valid.add(exact)
    summary, detail = [], []
    for key, g in games.items():
        p,f,j,family = key
        record = scene(g)
        if record["complete"]: complete.add(key)
        correct = {v:sum(n%2==0 and c==v and entry[0]==0 for (c,k,t,n),entry in g.items()) for v in VIEWS}
        assert sum(correct.values())==record["opened"]
        detail.append(dict(seed=i,arm=arm,panel=p,frame=f,opening=j,family=family,**record,**correct))
    for p in PANELS:
        for family in ("all",*families(p)):
            sub = [q for q in detail if q["panel"]==p and family in ("all",q["family"])]
            assert len(sub)==(N[p] if family=="all" else N[p]//3)
            summary.append(dict(seed=i,arm=arm,panel=p,family=family,groups=len(sub),
                      **{k:sum(v[k] for v in sub) for k in (*FIELDS,*VIEWS)}))
    return dict(passed=complete,unsafe=unsafe,valid=valid,actions=decisions),detail,summary


def contrast(i,records,left,right):
    result = []
    a,b = records[left],records[right]
    for name in PANELS:
        pick = lambda c: {q for q in c if q[0]==name}
        before,after = (pick(x["passed"]) for x in (a,b))
        old,new = (pick(x["unsafe"]) for x in (a,b))
        x,y = (pick(v["valid"]) for v in (a,b))
        assert a["actions"].keys()==b["actions"].keys()
        changed = sum(a["actions"][k]!=b["actions"][k] for k in a["actions"] if k[0]==name)
        special = "indirect" if name=="subtext" else "new"
        freq = lambda s: sum(v[-1]==special for v in s)
        result.append(dict(seed=i,base=left,arm=right,panel=name,earlier=len(before),correct=len(after),
            fixed=len(after-before),spoiled=len(before-after),net=len(after)-len(before),
            target=special,target_net=freq(after)-freq(before),wrong=len(new),fresh=len(new-old),removed=len(old-new),
            valid=len(y),recovered=len(y-x),lost=len(x-y),different=changed))
    return result


def gate(rows_,total):
    assert len(rows_)==4
    b = {v["panel"]:v for v in rows_}
    u = b["request"]
    meets = int(u["net"]>=6 and u["target_net"]>=2)
    prior = int(max(b[p]["net"] for p in ("equal","chorus"))>=8)
    clean = int(all(v["spoiled"]<=2 and v["net"]>=0 and v["fresh"]==0 and v["lost"]<=2 for v in rows_)
                and b["subtext"]["target_net"]>=0)
    arms = [v for v in total if v["arm"]==u["arm"] and v["family"]=="all"]
    rare, = [v for v in total if v["arm"]==u["arm"] and v["family"]=="new" and v["panel"]=="request"]
    assert len(arms)==4
    absolute = int(all(v["complete"]*10>=9*v["groups"] and not v["quiet_failed"]
                and all(v[m]*20>=19*8*v["groups"] for m in VIEWS) for v in arms)
                and rare["complete"]*10>=9*rare["groups"])
    relative = int(meets and clean and (prior or u["base"]=="outlet"))
    return dict(seed=u["seed"],base=u["base"],arm=u["arm"],test=meets,earlier=prior,
                protected=clean,absolute=absolute,relative=relative,qualified=absolute*relative)


def total(table):
    result = dict(groups=[],summary=[],changes=[],gates=[])
    seeds = [m["seed"] for m in table["runs"]]
    assert seeds and len(set(seeds))==len(seeds)
    assert all({v["seed"] for v in rows_}==set(seeds) for rows_ in table.values())
    for m in table["runs"]:
        i=m["seed"]
        data = {k:[v for v in table[k] if v["seed"]==i] for k in RAW[1:]}
        assert m["design"]==pin(audit(i)) and m["parameters"]==52775357
        assert all(m[k]==pin(v) for k,v in data.items())
        assert [v["arm"] for v in data["fits"]]==list(ARMS)
        assert len({v["start"] for v in data["fits"]})==1
        logs = buckets(data["steps"],"arm")
        assert set(logs)=={(a,) for a in ARMS}
        assert len({pin([(q["batch"],q["words"]) for q in v]) for v in logs.values()})==1
        for v in data["fits"]:
            a = v["arm"]
            steps = logs[a,]
            assert v["replay"]==10 and v["possible"]==7047 and v["extra"]==COUNT[a]
            assert v["exposures"]==131072 and v["words"]==sum(r["words"] for r in steps)
            assert v["words"]==audit(i)["train"]["words"]*8
            assert v["updates"]==4096 and [q["j"] for q in steps]==list(range(1,4097))
            for j in range(0,len(steps),512):
                assert sorted(q["batch"] for q in steps[j:j+512])==list(range(512))
            assert all(0<=q["groups"]*4<=q["correct"]<=32 for q in steps)
        assert [v["arm"] for v in data["models"]]==list(EXAMS)
        groups = buckets(data["items"],"arm")
        assert set(groups)=={(a,) for a in EXAMS}
        answers, totals = {}, []
        for a in EXAMS:
            answers[a],part,t = score(i,a,groups[a,])
            result["groups"].extend(part)
            totals.extend(t)
        result["summary"].extend(totals)
        for a,b in COMPARE:
            z = contrast(i,answers,a,b)
            result["changes"].extend(z)
            result["gates"].append(gate(z,totals))
        for a in ARMS:
            before = [a+"_early"]+([] if a=="fixed" else [a+"_head_fixed_body","fixed_head_"+a+"_body"])
            for b in before:result["changes"].extend(contrast(i,answers,b,a))
    return result


def verify():
    data={k:list(rows(k,PREFIX)) for k in RAW}
    rebuilt=total(data)
    for k,v in rebuilt.items():assert v==list(rows(k,PREFIX)),k
    for q in rebuilt["gates"]:print("MIDPOINT gate",*q.values())
    for q in rebuilt["summary"]:
        if q["arm"] in ARMS and q["family"]=="all":
            print("MIDPOINT",*[q[k]for k in ("seed","arm","panel","groups","complete","quiet_failed","go_missed","role_ranked")])


if __name__=="__main__":verify()
