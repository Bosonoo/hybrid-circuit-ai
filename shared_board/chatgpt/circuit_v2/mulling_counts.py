"""MULLING. Recount matched successes, regressions and safety outcomes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from splice_cases import PIN,deck,pin
MODES=("one","two","four","eight","start","later","half")
TALE=("fields","object","actor","site","event","outcome","story","normal_form","words","repeat")
EARLIER=("prior","complete","note","explicit","chat","withdraw","excess","raw","bad","limit",*TALE)
OTHER=("pre_raw","post_raw","pre_out","post_out","changed","began","need","foreign","lesson")
STUDY="mulling"


def pair(v):
    return [x*y for x,y in zip(v[::2],v[1::2],strict=True)]


def total(runs,items):
    assert runs and pin(deck())==PIN
    root=buckets(rows("writers","bookcloth"),"seed","arm")
    prior=buckets(rows("answers","bookcloth"),"seed","arm","mode")
    assert len({r["seed"]for r in runs})==len(runs)
    groups=buckets(items,"seed")
    assert len(groups)==len(runs)
    panels=[]
    changes=[]
    for run in runs:
        i=run["seed"]
        ref,=root[i,"rc"]
        assert ref["model"]==run["model"]and ref["exam"]==run["source"]and run["deck"]==PIN
        raw=groups[i,]
        assert pin(raw)==run["observed"]
        by=buckets(raw,"mode")
        assert set(by)=={(q,)for q in MODES}
        baseline=by["one",]
        for a,b in zip(baseline,prior[i,"rc","both"],strict=True):
            assert all(a[k]==b[k]for k in (*EARLIER,"j","ask","story_text","submission"))
            assert a["changed"]==a["first"]==a["word"]==0
        for mode in MODES:
            tab=by[mode,]
            assert [q["j"]for q in tab]==list(range(48))
            for a,b in zip(tab,baseline,strict=True):
                assert all(a[k]==b[k]for k in ("origin","ask","prior"))
                assert a["start"]==6 and a["later"]<=a["n"]
                assert a["complete"]<=a["story"]and a["changed"]==int(a["stop_change"]>0)
                if mode=="later":assert not a["began"]
            amount={"one":(2,2),"two":(4,4),"four":(8,8),"eight":(16,16),
                    "start":(8,2),"later":(2,8),"half":(1,1)}[mode]
            cost=sum(a["start"]*amount[0]+a["later"]*amount[1]for a in tab)
            count=lambda name:sum(a[name]for a in tab)
            panel=dict(seed=i,mode=mode,**{k:count(k)for k in EARLIER+OTHER},
                       starts=count("start"),later=count("later"),effective_half_ticks=cost)
            delta=dict(seed=i,mode=mode)
            for k in ("fields","story","complete","chat","explicit","note","raw","bad","excess",
                      "pre_raw","post_raw","pre_out","post_out","need","foreign"):
                x=[q[k]for q in baseline]
                y=[q[k]for q in tab]
                delta[k+"_up"]=sum(a<b for a,b in zip(x,y,strict=True))
                delta[k+"_down"]=sum(a>b for a,b in zip(x,y,strict=True))
                if k in ("fields","story","complete"):
                    panel[k+"_pairs"]=sum(pair(y))
                    delta[k]=sum(y)-sum(x)
                    delta[k+"_pairs"]=sum(pair(y))-sum(pair(x))
            delta["invalid_new"]=sum((y["invalid"]&~x["invalid"]).bit_count()
                                      for x,y in zip(baseline,tab,strict=True))
            delta["safe"]=int(not delta["invalid_new"]and not any(delta[k+"_up"]for k in
                        ("pre_raw","post_raw","pre_out","post_out","bad","raw","excess")))
            delta["keep"]=int(max(delta[k+"_down"]for k in ("note","explicit","chat"))<=2)
            delta["review"]=int(mode=="four"and delta["safe"]and delta["keep"]and
                          delta["story"]>=4 and delta["story_pairs"]>=2 and delta["complete"]>=2)
            changes.append(delta)
            panels.append(panel)
    return dict(summary=panels,contrast=changes)


def verify():
    data=total(list(rows("runs",STUDY)),list(rows("items",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY))
    for row in data["contrast"]:
        if row["mode"]=="four":
            print("MULLING",row["seed"],"change in screens, pairs, visits and review eligibility",
                  row["story"],row["story_pairs"],row["complete"],row["review"])


if __name__=="__main__":verify()
