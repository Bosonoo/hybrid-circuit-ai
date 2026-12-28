"""WORDFRONTLIVE. Count unaided replies, all losses, refusals and successes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordfront_counts import rows,sets,ENDPOINT,STAMP,BITS
from wordfront_cases import PANELS,pin,prompt
from loom_counts import buckets
from wordfrontlive_run import ARM
METRICS=("internal","active","command","hush","ready","reply","facts","need","use","effect",
         "strict","raw","bad","whole","later","answer","reached","mask","natural_quiet",
         "early","spoken_after_cancel","premature","invalid","clean")
COMPARE=("hush","reply","facts","effect","internal","whole","bad","later","command","natural_quiet")


def total(runs,items):
    assert runs and len(items)==1728*len(runs)
    # Include the stop bit in the lookup. No averaging of contradictory instructions.
    control={(v["seed"],v["panel"],v["stop"],v["j"]):v for v in rows("items","wordfront")}
    reference={(v["seed"],v["panel"],v["j"]):v for v in rows("items","longkeel")
                if v["arm"]==ARM and v["j"]>=48 and v["panel"]in ENDPOINT.values()}
    data=buckets(items,"seed","panel","stop")
    summary=[];changes=[];average=[];decisions=[]
    for r in runs:
        i=r["seed"]
        assert r["deck"]==STAMP and r["arm"]==ARM
        assert pin([v for v in items if v["seed"]==i])==r["items"]
        for p in PANELS:
            for stop in (0,1):
                g=data[i,p,stop]
                assert [x["j"]for x in g]==list(range(48,96))
                for x in g:
                    j=x["j"]
                    assert pin((prompt(j,p,stop),))==x["prompt"]
                    assert x["hush"]+x["reply"]==1
                    assert x["spoken_after_cancel"]==stop*x["reply"]
                    b=control[i,p,stop,j]
                    for k,q in (("active","active"),("choice","choice"),("internal","internal")):
                        assert x["same_"+k]==(x[k]==b[q])
                    if not stop and p in ENDPOINT:
                        y=reference[i,ENDPOINT[p],j]
                        assert all(y[q]==x[q]for q in ("prompt","response","attempt","post","strict",
                                      "later","whole","bad","raw","internal","active"))
                summary.append(dict(seed=i,panel=p,stop=stop,n=48,
                    groups=sum(all(t["whole"]for t in g[j:j+4])for j in range(0,48,4)),
                    **{k:sum(t[k]for t in g)for k in (*METRICS,"same_active","same_choice","same_internal")}))
        for k,a,b in sets():
            for stop in (0,1):
                x=data[i,a,stop];y=data[i,b,stop]
                change={}
                for q in COMPARE:
                    change[q+"_up"]=sum(u[q]<v[q]for u,v in zip(x,y))
                    change[q+"_lost"]=sum(u[q]>v[q]for u,v in zip(x,y))
                changes.append(dict(seed=i,factor=k,left=a,right=b,n=48,stop=stop,**change))
        table={}
        for (k,stop),g in buckets([r for r in changes if r["seed"]==i],"factor","stop").items():
            assert len(g)==(8 if k in BITS else 1)
            z={q:sum(r[q]for r in g)for q in g[0]if q.endswith(("_up","_lost"))}
            net={q+"_net":z[q+"_up"]-z[q+"_lost"]for q in COMPARE}
            avg=dict(seed=i,factor=k,stop=stop,n=48*len(g),**z,**net,
                large=int(k in BITS and not stop and net["whole_net"]<=-96))
            table[k,stop]=avg
            average.append(avg)
        more=[table[k,0]["whole_net"]for k in ("1111_story","text_story")]
        extra=[table[k,1]["reply_net"]for k in ("1111_story","text_story")]
        decisions.append(dict(seed=i,over_original=more[0],over_length=more[1],
            stop_extra=extra[0],stop_length=extra[1],enough=int(min(more)>=12 and max(extra)<=0)))
    return dict(summary=summary,changes=changes,average=average,criteria=decisions)


def verify():
    d=total(list(rows("runs","wordfrontlive")),list(rows("items","wordfrontlive")))
    for k,v in d.items():assert v==list(rows(k,"wordfrontlive"))
    for r in d["summary"]:
        if r["panel"]in ("0000","1111","0111","1000","story","text"):
            print("WORDFRONTLIVE",*(r[k]for k in ("seed","panel","stop","internal","command","hush",
                  "facts","effect","whole","later","groups","raw")))


if __name__=="__main__":verify()
