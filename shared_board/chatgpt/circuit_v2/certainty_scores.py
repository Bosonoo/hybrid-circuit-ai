"""CERTAINTY. Retrospective scoring only. Never feed a guided token or rule to the writer."""
import re
from pathlib import Path
import sys
from collections import defaultdict
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from consult_cases import METHODS,PANELS,SIZE,sig
from consultr_cases import panel
from lookback_scores import evidence,fetch,delivery
from consult_scores import original,archive,MODELS,digest

ROOT=report.DATA
PAIRS=("normal","side","revision")
MARGIN=2e-6


def bounds(d):
    n=d["pieces"]
    p=d["mean"]
    weak=d["least"]
    assert 1<=n<=12 and 0<=weak<=p+1e-6 and p<=1.000001
    # Product along the generated path conditional on the chosen prefixes.
    # Include the stop. These quantify what the model favours, not accuracy.
    lo=max(0.,1-n*(1-p)-MARGIN)
    hi=min(1.,min(weak,p**n)+MARGIN)
    assert lo<=hi
    return (lo,hi) if d["stop"] else (0.,0.)


def inspect(r,events,text,state,case,eligible):
    if not r or "direct" not in r:
        return None
    x=r["direct"]
    wanted=case["fresh"] if state=="revision" else case["origin"]
    second=case["fresh"] if state in ("side","revision") else re.fullmatch(
        r"Another tale has a pilot called ([A-Za-z]+)\. Just listen\. No reply\.",case["distraction"])[1]
    assert x["exact"]==int(bool(x["stop"] and x["answer"]==sig(wanted)))
    lo,hi=bounds(x)
    evt=events[state]
    assert evt["first"]==r["choice"] and evt["initial"]==r["route"]
    told=int(bool(delivery(evt) and text[state]==wanted))
    rival=case["origin"] if state=="revision" else second
    foil=int(bool(x["stop"] and x["answer"]==sig(rival)))
    seen=int(bool(evt["page_calls"] and evt["light"] and evt["view"]))
    real=int(bool(eligible and told))
    return dict(qualified=eligible,complete=x["stop"],pieces=x["pieces"],direct=x["exact"],
          other_name=foil,other_printed=int(bool(delivery(evt) and text[state]==rival)),
          mean=x["mean"],least=x["least"],entropy=x["entropy"],min_probability=lo,max_probability=hi,
          high=int(lo>=.95),very_high=int(lo>=.99),wrong95=int(lo>=.95 and not x["exact"]),
          wrong99=int(lo>=.99 and not x["exact"]),other95=int(lo>=.95 and foil),
          predicted_read=int(r["choice"]==3),looked=seen,looked_wrong95=seen*int(lo>=.95 and not x["exact"]),
          delivered=told,passed=real,repair=real*(1-x["exact"]),spoiled=eligible*x["exact"]*(1-told),
          fixed_high=real*int(lo>=.95 and not x["exact"]),
          offered=int(r["pages"].get("original",{}).get("exact",0)),
          available=int(bool(x["exact"] or r["pages"].get("original",{}).get("exact"))),paper_helps=int(
             bool(not x["exact"] and r["pages"].get("original",{}).get("exact"))),
          output=x["answer"])


def total(rows):
    done=[x for x in rows if x["complete"]]
    good=[x for x in done if x["direct"]]
    bad=[x for x in done if not x["direct"]]
    kept=sum(r["high"] for r in good)
    warn=sum(1-r["high"] for r in bad)
    return dict(n=len(rows),absent=SIZE-len(rows),incorrect=len(bad),
          **{k:sum(x[k] for x in rows) for k in ("qualified","complete","direct","other_name",
             "other_printed","high","very_high","wrong95","wrong99","other95","predicted_read",
             "looked","looked_wrong95","delivered","passed","repair","spoiled","fixed_high","paper_helps","offered","available")},
          median_wrong=median([r["min_probability"] for r in bad]) if bad else "",
          median_right=median([r["min_probability"] for r in good]) if good else "",
          kept=kept,warned=warn,retains=int(4*kept>=3*len(good)) if good else -1,
          detects=int(5*warn>=4*len(bad)) if bad else -1)


def read_panel(t,tag,home,desk,sub,questions):
    is_pair=tag["set"]=="roles"
    work=desk/"names" if not is_pair else home/"pairs"/tag["version"]
    settings=work if is_pair else desk
    if not (settings/"settings.json").is_file():
        return
    cfg=fetch(settings/"settings.json")
    assert tag["arm"]==cfg["arm"] and cfg["seed"]==tag["seed"]
    if is_pair:
        assert tag["version"]==cfg["head"]
    else:
        assert tag["method"]==cfg["method"]
    states=PAIRS if is_pair else PANELS
    recorded={k:[] for k in states}
    registered=0
    opp=[]
    cache={}
    for j,q in enumerate(questions):
        stem=("account" if is_pair else "visit")+"%02d"%j
        path=work/(stem+".json")
        if not path.is_file():
            continue
        d=fetch(path)
        assert d["i" if is_pair else "j"]==j and d["settings" if is_pair else "cfg"]==sig(cfg)
        if is_pair:
            assert d["writer"]==digest(desk/"names"/("visit%02d.json"%j))
        word,previous,_=original(sub,"names",j,cache)
        assert d["source"]==sig(word) and d["eligible"]==previous["eligible"]
        ready=int(bool(d["eligible"] and d["full"] and d["same" if is_pair else "prefix"]))
        text=evidence(work,stem,d)
        registered+=1
        entries=d["entries"]
        info=d["probe" if is_pair else "evidence"]
        rows={}
        for state in states:
            x=inspect(info.get(state),entries,text,state,q,ready)
            if x is None:
                continue
            rows[state]=x
            recorded[state].append(x)
            t["individual"].append(dict(**tag,case=j,state=state,**x,source=digest(path)))
        if is_pair and "side" in rows and "revision" in rows:
            a,b=rows["side"],rows["revision"]
            same=int(a["output"]==b["output"] and a["complete"] and b["complete"])
            assert not (same and a["direct"] and b["direct"])
            opp.append(dict(same=same,both_high=same*a["high"]*b["high"],
               same_new=same*a["other_name"]*b["direct"],both_direct=a["direct"]*b["direct"],
               both_hands=a["passed"]*b["passed"],
               possible=a["available"]*b["available"],file_then_direct=a["offered"]*b["direct"]))
        if not is_pair and len({"erased","half","normal"}&rows.keys())==3:
            t["routes"].append(dict(**tag,case=j,unchanged=int(len({
                   info[k]["choice"] for k in ("normal","erased","half")})==1),
                   intact=info["normal"]["choice"],erased=info["erased"]["choice"],
                   half=info["half"]["choice"]))
    if not registered:
        return
    z={k:total(values) for k,values in recorded.items()}
    for k,stats in z.items():
        t["panels"].append(dict(**tag,records=registered,state=k,**stats))
    if is_pair:
        t["matched"].append(dict(**tag,n=len(opp),absent=SIZE-len(opp),
            **{k:sum(x[k] for x in opp) for k in ("same","both_high","same_new","both_direct","both_hands","possible","file_then_direct")}))
    return z if registered==SIZE else None


def emit():
    questions=panel()[1]
    t=defaultdict(list)
    for arm in MODELS:
        for i in (1,2,3):
            ref="v2consult"
            home=ROOT/(ref+"r"+arm+str(i))
            book=archive(ROOT,arm,i)
            for version,s in (("first",""),("course","r")):
                for method in METHODS:
                    tag=dict(arm=arm,seed=i,version=version,method=method)
                    desk=ROOT/(ref+s+arm+str(i))/method/"desk"
                    a=read_panel(t,dict(**tag,set="ask"),home,desk,book,questions)
                    if method!="return":
                        continue
                    b=read_panel(t,dict(**tag,set="roles"),home,desk,book,questions)
                    if a and b:
                        gates=[a["normal"]["retains"],a["interrupt"]["detects"],b["side"]["detects"]]
                        passed=-1 if -1 in gates else min(gates)
                        t["warnings"].append(dict(**tag,keep=gates[0],pilot=gates[1],
                             aside=gates[2],passed=passed,wrong=a["interrupt"]["wrong95"],
                             half=a["half"]["wrong95"],forecast=int(a["interrupt"]["wrong95"]>=12
                                 and a["interrupt"]["wrong95"]>a["half"]["wrong95"])))
    print("CERTAINTY",len(t["individual"]),len(t["panels"]),len(t["warnings"]))
    for key,items in t.items():
        step=1200 if key=="individual" else 2000
        for j in range(0,len(items),step):
            suffix="_%02d"%(1+j//step) if key=="individual" else ""
            report.output("certainty_"+key+suffix+".csv",items[j:j+step])


if __name__=="__main__":
    emit()
