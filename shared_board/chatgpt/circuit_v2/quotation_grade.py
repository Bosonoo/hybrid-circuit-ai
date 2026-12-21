"""No examiner access during execution. Recount GIFTBOX choices using matched histories."""
from collections import defaultdict
from pathlib import Path
import random
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g

SEED=9033791
REPEATS=128


def summarize(doc,parent,mode):
    originals=parent["answers"]
    packets=defaultdict(list)
    parts=defaultdict(list)
    cases=defaultdict(list)
    table=defaultdict(list)
    for v in originals:
        d,j,s,r,t,q=(v[m] for m in ("d","j","switch","route","t","q"))
        key=f"{d}{s}{r}{t}{q}"
        x=doc[key]
        look=x["checks"][j]
        copy=x["copy"][j]
        native=x["native"][j]
        assert all(z in (0,1) for z in (look,copy,native))
        assert max(copy,native)<=look==v["look"]
        original=v["chosen"]
        revised=v["own" if copy else "direct"]
        earlier=v["own" if native else "direct"]
        current=parent["opening"][d*g.N+j]
        assert (current["d"],current["j"])==(d,j)
        truth=g.answers(current["choice"],s,r)[q]
        actual=g.normalized(x["said"][j])
        assert int(actual==truth)==revised
        first=g.answers(current["choice"],0,r)[q]
        stale=int(v["valid"] and s and q>0 and actual==first and v["direct"])
        row=dict(d=d,j=j,switch=s,route=r,t=t,q=q,ack=v["ack"],valid=v["valid"],original=original,
           revised=revised,direct=v["direct"],permission=earlier,look=look,quote=copy,native=native,
           available=v["own"],activity=x["active"][j],support=x["support"][j],enable=x["contact"][j],
           recovered=revised*(1-original),dropped=original*(1-revised),
           given_up=original*(1-v["direct"])*(1-revised),original_repair=v["repair"],old_harm=v["spoil"],
           harm=v["direct"]*(1-revised),repair=revised*(1-v["direct"]),stale=stale,old_stale=v["new_stale"],
           old_colour=int(q==2 and v["spoil"] and g.normalized(x["prior"][j]) in g.COLOURS),
           colour=int(q==2 and v["direct"] and not revised and actual in g.COLOURS),
           fingerprint=g.signature(x["said"][j]),end=x["after"],blocked=x["said"][j]["blocked"])
        assert all(math.isfinite(row[z]) for z in ("support","enable"))
        packets[key].append(row)
        parts[q].append(row)
        cases[d,j,s,r].append(row)
        table["items"].append(row)
    assert len(packets)==48 and len(cases)==96
    items=table["items"]
    assert len(items)==576
    rng=random.Random(SEED)
    random_counts=[0]*REPEATS
    expected=0.
    for key in sorted(packets):
        b=sorted(packets[key],key=lambda x:x["j"])
        assert [z["j"] for z in b]==list(range(g.N))
        eligible=[i for i in range(g.N) if b[i]["look"]]
        keep=sum(v["quote"] for v in b)
        denied=sum(v["direct"] for v in b)
        difference=[v["available"]-v["direct"] for v in b]
        expected+=denied+sum(difference[i] for i in eligible)*keep/max(1,len(eligible))
        for j in range(REPEATS):
            random_counts[j]+=denied+sum(difference[i] for i in rng.sample(eligible,keep))
    table["reassigned"]=[dict(draw=j,correct=n) for j,n in enumerate(random_counts)]
    count=lambda k:sum(x[k] for x in items)
    ack=lambda k:sum(x[k]*x["ack"] for x in items)
    for q in range(3):
        b=parts[q]
        assert len(b)==192
        ks=("original","revised","look","quote","native","permission","available","direct","recovered",
            "dropped","old_harm","harm","repair","given_up","old_stale","stale","old_colour","colour")
        table["forms"].append(dict(q=q,n=len(b),**{k:sum(x[k] for x in b) for k in ks}))
    groups=defaultdict(list)
    for (d,j,s,r),b in cases.items():
        assert len(b)==6 and len({v["ack"] for v in b})==1
        scores={k:int(all(x["ack"] and x[k] for x in b)) for k in ("original","revised","direct","permission")}
        row=dict(d=d,j=j,switch=s,route=r,**scores)
        groups[d,j].append(row)
        table["worlds"].append(row)
    assert len(groups)==24 and all(len(v)==4 for v in groups.values())
    passed={k:int(all(x["revised"] for x in b)) for k,b in groups.items()}
    openings=parent["opening"]
    valid=sum(x["valid"] for x in openings)
    distinct=sum(x["different"] for x in openings[:g.N])
    pairs=sum(passed[0,j]*passed[1,j]*openings[j]["different"] for j in range(g.N))
    least=min(sum(x["revised"]*x["ack"] for x in parts[q] if x["t"]==t) for q in range(3) for t in range(2))
    full=int(mode=="free" and valid>=20 and distinct>=8 and pairs>=6 and sum(passed.values())>=16 and least*5>=384)
    original=count("original")
    revised=count("revised")
    assert revised==original+count("recovered")-count("dropped")
    assert revised==count("direct")+count("repair")-count("harm")
    old=table["forms"][0]
    loc=table["forms"][2]
    lost=sum(x["original"]*(1-x["revised"]) for x in table["worlds"])
    kept=sum(x["revised"] for x in table["worlds"])
    before=sum(x["original"] for x in table["worlds"])
    passed_gate=int(revised>=original+12 and ack("revised")>=ack("original")+6 and
                 revised>=count("direct")+6 and revised+1.e-9>=expected+6 and
                 2*loc["harm"]<=loc["old_harm"] and old["revised"]>=old["original"]-2 and
                 not lost and count("stale")<=count("old_stale"))
    score=dict(mode=mode,n=len(items),views=count("look"),quotes=count("quote"),
        original=original,revised=revised,denied=count("direct"),native=count("permission"),
        acknowledged=ack("revised"),old_ack=ack("original"),
        mean_reassigned=sum(random_counts)/REPEATS,expected=expected,
        lost_repairs=count("given_up"),saved=count("recovered"),harm=count("harm"),
        old_harm=count("old_harm"),stale=count("stale"),old_stale=count("old_stale"),
        worlds=kept,previous=before,lost=lost,minimum=least,opposite=pairs,starts=sum(passed.values()),
        historical_gate=full,qualifies=passed_gate*int(mode=="free"),diagnostic=passed_gate)
    return dict(table),score
