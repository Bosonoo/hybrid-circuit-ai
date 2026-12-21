"""Examiner-only truth and transfer scores for READIN."""
from collections import defaultdict
import giftbox_cases as g
from giftbox_grade import accepted

OPTIONS=("direct","late","empty","own","twin")


def evaluate(a,b,s,r,q,words):
    actual=g.answers(a,s,r)[q]
    original=g.answers(a,0,r)[q]
    rival=g.answers(b,s,r)[q]
    valid=int(a in (0,1))
    distinct=int(valid and b in (0,1) and a!=b)
    hit={k:int(v==actual) for k,v in words.items()}
    evidence=int(distinct and hit["own"] and words["twin"]==rival)
    stats={}
    for k in OPTIONS:
        stats[k]=dict(valid=valid,different=distinct,hit=hit[k],
              restored=(1-hit["direct"])*hit[k],lost=hit["direct"]*(1-hit[k]),
              repeated=int(valid and words[k]==g.COLOURS[a]),
              colour=int(words[k] in g.COLOURS),place=int(words[k] in g.PLACES),
              stale=int(s and q>0 and valid and words[k]==original),
              opposite=int(distinct and words[k]==rival),same=int(words[k]==words["direct"]))
    return stats,evidence


def outcome(summary,journeys,groups):
    def read(k,q):
        return summary[k,q]["hit"]
    dif=[read("own",q)-read("direct",q) for q in range(3)]
    blank=read("own",2)-read("empty",2)
    stale=sum(summary["own",q]["stale"]-summary["direct",q]["stale"] for q in (1,2))
    change=journeys["own"]-journeys["direct"]
    benefit=int(min(dif[:2])>=-3 and min(dif[2],blank)>=10 and stale<=0 and change>=0)
    transfer=int(groups>=6)
    return dict(original=dif[0],current=dif[1],location=dif[2],against_blank=blank,stale_added=stale,
            visits_added=change,passed=benefit,transfer=transfer,promote=int(benefit and transfer and change>=2))


def measure(prior,results):
    assert len(results)==48 and results.keys()==prior["actions"].keys()
    table=defaultdict(list)
    worlds=defaultdict(list)
    scores=defaultdict(list)
    pairs=defaultdict(list)
    for d in g.DRAWS:
        first=prior["inputs"][str(d)]
        peer=prior["inputs"][str(1-d)]
        for s,r in g.HISTORIES:
            key=f"{d}{s}{r}"
            old=prior["worlds"][key]
            observed=set()
            for t,forms in enumerate(g.QUERIES):
                for q,question in enumerate(forms):
                    ix=f"{key}{t}{q}"
                    pre=prior["actions"][ix]
                    record=results[ix]
                    assert record["question"]==pre["question"]==g.signature(question)
                    assert record["before"]==old["proof"]==pre["state"]
                    assert record["direct"]==g.signature(pre["answers"]["direct"])
                    calls=record["branches"]
                    assert set(calls)==set(OPTIONS[2:])
                    observed.add(tuple(calls[a]["contact"] for a in OPTIONS[2:]))
                    table["evidence"].append(dict(d=d,s=s,r=r,t=t,q=q,initial=record["before"],
                        direct=record["after"],**{z:v["contact"] for z,v in calls.items()},
                        **{"end_"+z:v["after"] for z,v in calls.items()}))
                    for j in range(g.N):
                        a=g.choice(first["opening"][j])
                        b=g.choice(peer["opening"][j])
                        ack=accepted(first["pause"][j])*accepted(old["reply"][j])
                        word=dict(direct=pre["answers"]["direct"][j],late=pre["answers"]["own"][j],
                             **{z:v["answers"][j] for z,v in calls.items()})
                        report,test=evaluate(a,b,s,r,q,{z:g.normalized(v) for z,v in word.items()})
                        if q==2:
                            pairs[j].append((test,ack))
                        row=dict(d=d,j=j,s=s,r=r,t=t,q=q,ack=ack,exchange=test)
                        for arm,v in report.items():
                            item=dict(**row,arm=arm,**v,pieces=len(word[arm]["ids"]),
                                      blocked=word[arm]["blocked"],output=g.signature(word[arm]))
                            table["trials"].append(item)
                            worlds[arm,d,j,s,r].append(item)
                            scores[arm,q].append(item)
            assert len(observed)==1
    summary={}
    for arm in OPTIONS:
        for q in range(3):
            group=scores[arm,q]
            assert len(group)==192
            scoresum={k:sum(x[k] for x in group) for k in
                     ("valid","different","hit","restored","lost","repeated","colour","place","stale",
                      "opposite","same","blocked")}
            assert scoresum["hit"]==sum(u["hit"] for u in scores["direct",q])+scoresum["restored"]-scoresum["lost"]
            totals=dict(arm=arm,q=q,n=len(group),**scoresum)
            table["questions"].append(totals)
            summary[arm,q]=totals
    visits=defaultdict(int)
    for (arm,d,j,s,r),rows in sorted(worlds.items()):
        assert len(rows)==6 and len({x["ack"] for x in rows})==1
        raw=int(all(x["hit"] for x in rows))
        success=raw*rows[0]["ack"]
        visits[arm]+=success
        table["visits"].append(dict(arm=arm,d=d,j=j,s=s,r=r,raw=raw,ack=rows[0]["ack"],success=success))
    assert len(worlds)==96*len(OPTIONS)
    for j,records in sorted(pairs.items()):
        assert len(records)==16
        a,b=[g.choice(prior["inputs"][str(d)]["opening"][j]) for d in g.DRAWS]
        table["pairs"].append(dict(j=j,different=int(min(a,b)>=0 and a!=b),moves=sum(u for u,v in records),
                   paired=int(all(u for u,v in records)),accepted=int(all(u*v for u,v in records))))
    groups=sum(x["paired"] for x in table["pairs"])
    totals=outcome(summary,visits,groups)
    result=dict(**totals,eligible=sum(x["different"] for x in table["pairs"]),
                paired=groups,moves=sum(x["moves"] for x in table["pairs"]),
                **{"visit_"+k:v for k,v in visits.items()},
                **{"location_"+k:summary[k,2]["hit"] for k in OPTIONS})
    return dict(table),result
