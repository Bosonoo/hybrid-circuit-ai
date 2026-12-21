"""WORDTRACE. Report table of sources, per-answer decisions and intervention damage."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from wordtrace_run import (digest,read,signature,MODELS,VARIANTS,definitions,label,path,EPS,
                      ROLES,PANELS,VIEWS,FRESH,TIE,answer)
from wholeword_train import directory
from rollcall_cases import alphabet

ROOT=report.DATA


def load(p):
    return report.read(p.relative_to(ROOT))


def summarize(rows,key):
    def stats(r):
        x=r["details"]
        raw=r["arms"]["ordinary"]
        y=r["arms"][key]
        missed=1-raw["right"]
        wrong=1-y["right"]
        op=r["policy"]>=.5
        assert raw["right"]<=raw["ended"] and y["right"]<=y["ended"]
        return dict(n=1,original=raw["right"],right=y["right"],fixed=missed*y["right"],
              spoiled=raw["right"]*wrong,miss=missed,stored=x["installed"],
              retained=x["available"],survived=x["remained"],selected=x["dominates"],
              lost=missed*(x["installed"]-x["available"]),late=missed*(x["remained"]-x["available"]),
              weak=missed*(1-x["installed"]),retained_miss=missed*x["available"],
              bad_address=int(missed and x["available"] and not x["dominates"]),
              unused=int(missed and x["available"] and not op),
              selected_miss=missed*x["dominates"],read_clear=missed*x["clear"],
              spoke_question=int(missed and raw["turn"]==x["turns"]-1),
              spoke_old=int(missed and raw["turn"]==0),
              spoke_later=int(missed and 0<raw["turn"]<x["turns"]-1),
              same_site=int(missed and raw["turn"]==x["chosen_turn"] and raw["position"]==x["chosen_slot"]),
              high=int(missed and raw["confidence"]>=.9),other=int(missed and raw["turn"]<0),
              tied=x["tie"],border=x["border"],open=int(op),kept_acc=int(x["available"] and raw["right"]))
    counts=[stats(r) for r in rows]
    s={k:sum(x[k] for x in counts) for k in counts[0]}
    assert s["right"]-s["original"]==s["fixed"]-s["spoiled"]
    assert s["miss"]==s["weak"]+s["lost"]+s["retained_miss"]
    assert s["miss"]==s["spoke_question"]+s["spoke_old"]+s["spoke_later"]+s["other"]
    s.update(net=s["fixed"]-s["spoiled"],max_error=max(x["details"]["error"] for x in rows))
    assert 0<=s["max_error"]<=EPS
    return s


def calculate(given):
    score={k:summarize(given,k) for k in VIEWS}
    a=score["ordinary"]
    assert a["n"]==72 and a["net"]==0
    return dict(right=a["original"],missing=a["miss"],retained=a["retained_miss"],
        weak=a["weak"],lost=a["lost"],select=a["bad_address"],unused=a["unused"],
        early=score["early"]["net"],query=score["query"]["net"],joint=score["joint"]["net"],
        gate=score["gate"]["net"],pre=score["before"]["net"],tied=a["tied"],border=a["border"],
        predict_rows=int(2*a["retained_miss"]>a["miss"]),predict_small=int(score["early"]["net"]<8),
        protect=int(score["early"]["net"]>=8),question=int(score["query"]["net"]>=8))


def check_row(r,views,original,case,decode):
    assert set(r["arms"])==set(views)
    z=r["details"]
    assert r["policy"]==original["opening"] and z["error"]<=EPS
    assert z["source"]<z["turns"]-1==len(case["turns"])-1
    assert z["surviving"]<=z["before"]+EPS<=z["deposit"]+2*EPS
    assert z["installed"]>=z["remained"]>=z["available"]
    assert z["dominates"]==int(z["read"]>z["rival"]+TIE)
    assert z["available"]==int(z["surviving"]>.5+TIE)
    assert z["installed"]==int(z["deposit"]>.5+TIE)
    assert z["remained"]==int(z["before"]>.5+TIE)
    assert r["arms"]["ordinary"]==answer(decode,{k:v for k,v in original.items() if k!="opening"},case)
    assert all(len(v["output"])==64 for v in r["arms"].values())


def build(t,arm,seed,tests,decode):
    folder=path(ROOT,arm,seed)
    if not (folder/"settings.json").exists():
        return
    ref=directory(ROOT,arm,seed)/"check"
    cfg=load(folder/"settings.json")
    assert cfg==label(arm,seed,ref)
    meta=dict(arm=arm,seed=seed)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k not in ("code","views")},**cfg["code"]))
    source=read(ref/"answers.private")
    done=(folder/"result.json").is_file()
    combined=defaultdict(list)
    expected={}
    for deck in PANELS:
        p=folder/(deck+".json")
        if not p.is_file():
            assert not done
            continue
        q=load(p)
        expected[deck]=digest(p)
        assert q["panel"]==deck and q["setup"]==signature(cfg) and set(q["rows"])==set(VARIANTS)
        t["evidence"].append(dict(**meta,deck=deck,seconds=q["seconds"],proof=expected[deck],done=int(done)))
        views=VIEWS if deck in FRESH else ("ordinary",)
        for variant,rows in q["rows"].items():
            header=dict(**meta,deck=deck,variant=variant)
            for j,(entry,original,case) in enumerate(zip(rows,source[deck],tests[deck],strict=True)):
                check_row(entry,views,original[variant],case,decode)
                who=dict(**header,index=j,field=case["field"],pair=case["trial"],
                        style=case["style"],side=case["index"])
                t["sites"].append(dict(**who,policy=entry["policy"],**entry["details"]))
                for view in views:
                    t["answers"].append(dict(**who,view=view,**entry["arms"][view]))
            if deck in FRESH:
                combined[variant].extend(rows)
            for view in views:
                t["panels"].append(dict(**header,view=view,**summarize(rows,view)))
            if deck=="change":
                for j,k in enumerate(("applied","unrelated","discussed","retained")):
                    t["edits"].append(dict(**header,part=k,**summarize(rows[j::4],"ordinary")))
    if done:
        assert load(folder/"result.json")==dict(config=signature(cfg),panels=expected)
        for variant,rows in combined.items():
            who=dict(**meta,variant=variant)
            t["decisions"].append(dict(**who,**calculate(rows)))
            for view in VIEWS:
                t["delayed"].append(dict(**who,view=view,**summarize(rows,view)))


class Plain:
    def __init__(self):
        self.tokens=alphabet(ROOT)

    def decode(self,values):
        return self.tokens.decode([x-8 for x in values])


def emit():
    t=defaultdict(list)
    tests,_,_=definitions(ROOT)
    codec=Plain()
    for i in (1,2,3):
        for arm in MODELS:
            build(t,arm,i,tests,codec)
    print("WORDTRACE",len(t["evidence"]),len(t["sites"]),len(t["decisions"]))
    for group,rows in t.items():
        if not rows:
            continue
        chunk=dict(sites=1950,answers=2800).get(group)
        if chunk:
            for j in range(0,len(rows),chunk):
                report.output("wordtrace_"+group+"_%02d.csv"%(1+j//chunk),rows[j:j+chunk])
        else:
            report.output("wordtrace_"+group+".csv",rows)


if __name__=="__main__":
    emit()
