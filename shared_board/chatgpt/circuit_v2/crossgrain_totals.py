"""Paired comparisons on the original 24 worlds. No fitted model."""
from collections import defaultdict
from itertools import product

MAPS=("within","east","opposite","west","left","right")
FORMS=("common","far")
OUTCOMES=("predict_job","predict_item","predict_effect","first_job","first_item","first_effect",
          "ask_job","ask_tool","ask_effect","direct","job","tool","signal","facts","event",
          "strict","ending","structure","action","masked","known","opposite_job","same_actor_group",
          "no_job","no_item","no_effect","account_seen","pair_seen","question_seen")
ANALYSE=("predict_job","ask_job","first_job","event")
PAIRS=("predict_job","ask_job","first_job","event","direct","facts")


def summarise(items):
    panels=[]
    paired=[]
    decision=[]
    split=[]
    indexed=defaultdict(dict)
    for z in items:
        assert 0<=z["j"]<24 and 0<=z["d"]<4
        assert z["form"]in FORMS and z["allocation"]in MAPS
        cell=indexed[z["seed"],z["arm"],z["form"],z["allocation"]]
        k=z["j"],z["d"]
        assert k not in cell
        cell[k]=z
    for (i,a,f,k),by in sorted(indexed.items()):
        old=indexed[i,a,f,"within"]
        assert len(by)==len(old)==96 and old.keys()==by.keys()
        header=dict(seed=i,arm=a,form=f,allocation=k)
        rows=list(by.values())
        for u in rows:
            assert all(u[x]in (0,1)for x in OUTCOMES)
            assert u["who"]==old[u["j"],u["d"]]["who"]
            assert u["who"]!=by[u["j"],u["d"]^2]["who"]
            assert u["item"]==by[u["j"],u["d"]^2]["item"]
            assert u["seen_group"]==int(u["item"]//3!=u["who"]//3)
            if not u["seen_group"]:assert not u["pair_seen"]
        effects={}
        for v in PAIRS:
            powers={(j,d):by[j,d][v]*by[j,d^2][v]for j,d in product(range(24),range(2))}
            effects[v+"_pair"]=sum(powers.values())
            effects[v+"_four"]=sum(powers[j,0]*powers[j,1]for j in range(24))
        panels.append(dict(**header,n=len(rows),**{s:sum(x[s]for x in rows)for s in OUTCOMES},
            **effects,same_input=sum(v["input_equal"]for v in rows),
            same_head=sum(v["heads_equal"]for v in rows),same_story=sum(v["text_equal"]for v in rows),
            same_ask=sum(v["asks_equal"]for v in rows),words=sum(v["words"]for v in rows)))
        for bit in (0,1):
            part=[v for v in rows if v["seen_group"]==bit]
            if part:split.append(dict(**header,eligible=bit,n=len(part),
                    **{s:sum(v[s]for v in part)for s in OUTCOMES}))
        if k=="within":continue
        for x in ANALYSE:
            def score(fn):
                gain=sum(fn(by,p)>fn(old,p)for p in old)
                loss=sum(fn(by,p)<fn(old,p)for p in old)
                return gain,loss
            r,s=score(lambda src,p:src[p][x])
            g,l=score(lambda src,p:src[p][x]*src[p[0],p[1]^2][x]*int(p[1]<2))
            paired.append(dict(**header,key=x,n=96,old=sum(v[x]for v in old.values()),
                now=sum(v[x]for v in by.values()),gain=r-s,up=r,down=s,pairs=48,pair_gain=g-l,pair_up=g,pair_down=l))
    for i,a,f in sorted(set(key[:3]for key in indexed)):
        on=[z for z in paired if z["seed"]==i and z["arm"]==a and z["form"]==f and
            z["allocation"]in ("east","opposite","west")]
        assert len(on)==12
        actual=lambda x:all(10*u["gain"]>=96 and 10*u["pair_gain"]>=48 for u in on if u["key"]==x)
        heads=all(u["gain"]*5>=96 for u in on if u["key"]=="predict_job")
        job=actual("ask_job")
        event=actual("event")
        decision.append(dict(seed=i,arm=a,form=f,forecast=int(heads),jobs=int(job),events=int(event),
                lead=int(a=="forecast" and heads and(job or event))))
    return dict(panels=panels,contrast=paired,decision=decision,exposure=split)
