"""MARBLING thresholds. Public recomputation uses ordinary outcomes alone."""
from collections import Counter

FORMS=("common","far")
ARMS=("original","plain","future","crossed")
OLD=("remember","change","talk","stop")
COUNT=("tokens","words","stop","blocked","sentences","lines","copied","span","shared",
       "trigrams","duplicate","repeated20","clean","structure","actor","hero_again",
       "job","tool","effect","signal","action","facts","one","callback","name_answer",
       "item_answer","math","amend","distinct","plot","recall","connected","whole",
       "reply_blocked","reply_stops")


def select(t,stem,seed,arm):
    return [r for r in t[stem]if r["seed"]==seed and r["arm"]==arm]


def panel(t,seed,arm):
    rows=select(t,"items",seed,arm)
    head=dict(seed=seed,arm=arm)
    assert len(rows)==96
    for f in FORMS:
        selected=[r for r in rows if r["form"]==f]
        detail={(r["j"],r["d"]):r for r in selected}
        assert len(selected)==len(detail)==48
        def groups(k):return sum(all(detail[j,d][k]for d in range(4))for j in range(12))
        scores={k:sum(r[k]for r in selected)for k in COUNT}
        for r in selected:
            assert r["clean"]==int(r["lines"]>0 and 2*r["copied"]<=r["lines"] and
                     r["duplicate"]*10<=r["trigrams"]and not r["repeated20"])
            assert r["structure"]==int(r["stop"]and r["words"]>=160 and r["sentences"]>=6)
            assert r["facts"]==r["job"]*r["tool"]*r["signal"]
            assert r["plot"]==r["actor"]*r["structure"]*r["facts"]*r["action"]*r["callback"]
            assert r["connected"]==r["plot"]*r["name_answer"]*r["item_answer"]*r["clean"]
            assert r["whole"]==r["connected"]*r["amend"]*r["distinct"]*r["math"]
        ok=scores["connected"]>=30 and scores["whole"]>=24 and groups("whole")>=5
        t["panels"].append(dict(**head,form=f,**scores,full=groups("whole"),drafts=groups("connected"),
                                   events=groups("facts"),possible=int(ok)))
    tests=select(t,"old",seed,arm)
    assert len(tests)==96
    for name in OLD:
        q=[z for z in tests if z["task"]==name]
        assert len(q)==24 and set(s["j"]for s in q)==set(range(24))
        t["retained"].append(dict(**head,task=name,right=sum(s["exact"]for s in q)))
    outside=select(t,"open",seed,arm)
    assert len(outside)==12 and sum(r["asked"]for r in outside)==6
    for flag in (1,0):
        data=[r for r in outside if r["asked"]==flag]
        t["outside"].append(dict(**head,asked=flag,**{k:sum(x[k]for x in data)for k in
            ("tokens","words","stop","structure","clean","blocked","quiet","flood","lines","copied","repeated20")},
             answers=sum(x["right"]>=0 for x in data),right=sum(x["right"]>0 for x in data)))


def comparisons(t,seed,arms):
    def visited(a):
        return {(s["form"],s["j"],s["d"]):s for s in select(t,"items",seed,a)}
    def retention(a):
        return {v["task"]:v["right"]for v in select(t,"retained",seed,a)}
    base=retention("original")
    for arm in arms:
        sk=retention(arm)
        lost=max(base[k]-sk[k]for k in OLD)
        old=int(lost<=1 and min(sk.values())>=20)
        rows=visited(arm)
        possible=int(all(r["possible"]for r in select(t,"panels",seed,arm)))
        useful=arm=="future"and all(k in arms for k in ("plain","crossed"))
        for other in arms:
            if other==arm:continue
            ref=visited(other)
            for f in FORMS:
                keys=[k for k in rows if k[0]==f]
                def diff(key):
                    return Counter(rows[k][key]-ref[k][key]for k in keys)
                delta=diff("whole")
                gain=delta[1]-delta[-1]
                if other in ("plain","crossed"):useful&=gain>=6
                changes={}
                for k in ("facts","plot","callback","recall","connected","clean"):
                    da=diff(k)
                    changes[k]=da[1]-da[-1]
                t["compare"].append(dict(seed=seed,arm=arm,against=other,form=f,
                         gain=gain,repaired=delta[1],spoiled=delta[-1],**changes))
        t["decision"].append(dict(seed=seed,arm=arm,**sk,loss=lost,retention=old,draft=possible,
                        benefit=int(useful),promote=int(useful and old and possible)))
