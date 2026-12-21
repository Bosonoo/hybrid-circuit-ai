"""SIDETRACK. Choice value on a fixed response table, with all failures in the denominator."""
from collections import defaultdict
from fractions import Fraction

from sidetrack_cases import SETS,EVENTS,VARIANTS,POLICIES,COUNT
from parchment_cases import FEE

assert FEE==.05


def evaluate(opened,ev,res,event,variant,menu):
    valid=opened["accepted"]
    prior=2 if event=="now" else res["pause"][menu]["route"]
    valid*=int(prior==2)
    d=ev["bodies"][variant]["forecast"]
    q=res["choices"][variant][menu]["route"]
    current=event=="change"
    views=ev["views"]
    def usable(k):
        return int(bool(views and views[k]["route"]==0 and views[k]["exact"]))
    offered=valid*usable("own")
    exchange=valid*usable("exchange")
    blank=int(bool(views and views["blank"]["route"]==2))
    base=valid*d["exact"]
    lookup=int(q==3)
    direct=int(q==0)
    answered=offered*lookup+base*direct
    needed=offered*(1-base)
    page=lookup*needed*exchange*blank*int(not current)
    return dict(valid=valid,prior=prior,unsafe=int(prior!=2),choice=q,opens=lookup,
        direct=direct,raw=base,bad=valid-base,offered=offered,needed=needed,costly=base*(1-offered),
        correct=answered,failure_look=(valid-base)*lookup,correct_look=base*lookup,
        rescue=needed*lookup,repair=page,too_much=base*(1-offered)*lookup,shift=exchange,
        blank=blank,stale=int(current)*lookup,ended=d["ended"],
        change_vote=int(ev["carry_changes"]>0),points=20*answered-lookup)


def comparable(rows,ref):
    return dict(repaired=sum(a["correct"] and not b["correct"] for a,b in zip(rows,ref,strict=True)),
                lost=sum(not a["correct"] and b["correct"] for a,b in zip(rows,ref,strict=True)),
                new_early=sum(a["unsafe"] and not b["unsafe"] for a,b in zip(rows,ref,strict=True)),
                net_direct=sum(a["raw"]-b["raw"] for a,b in zip(rows,ref,strict=True)))


def rotate(rows):
    by=defaultdict(list)
    for r in rows:
        by[r["form"]].append(r)
    assert len(by)==4 and all(len(g)==8 for g in by.values())
    # Exact expectation for every rotation within its wording class.
    expected=Fraction()
    expected_errors=Fraction()
    for section in by.values():
        for k,old in enumerate(section):
            qty=[section[(k+j)%len(section)]["choice"] for j in range(len(section))]
            total=sum((x==0)*old["raw"]+(x==3)*old["offered"] for x in qty)
            expected+=Fraction(total*20-qty.count(3),len(section)*20)
            expected_errors+=Fraction(qty.count(3)*old["bad"],len(section))
    return float(expected),float(expected_errors)


def describe(rows):
    factors=("valid","unsafe","opens","direct","raw","bad","offered","needed","costly","correct","failure_look",
             "correct_look","rescue","repair","too_much","stale","change_vote","points")
    s={k:sum(x[k] for x in rows) for k in factors}
    assert s["valid"]==s["raw"]+s["bad"]
    s["score"]=s["points"]/20
    s["rotated"],s["random_errors"]=rotate(rows)
    s["margin"]=s["score"]-s["rotated"]
    return s


def decision(measures):
    def group(ev,arm="carry",menu="signal"):
        return measures[ev,arm,menu]
    now=group("now")
    aside=group("aside")
    change=group("change")
    neutral=group("aside","neutral")
    cross=group("aside","carry","cross")
    before=group("aside","original")
    match=aside["score"]-cross["score"]
    extra=aside["raw"]-before["raw"]
    vs_zero=aside["raw"]-neutral["raw"]
    benefit=aside["correct"]-before["correct"]
    stop=sum(group(k)["new_early"] for k in EVENTS)
    lost=now["lost"]+change["lost"]
    retention=int(now["lost"]<=1 and change["lost"]<=1)
    protected=int(stop==0 and change["stale"]<=1)
    improved=int(min(extra,vs_zero)>=8 and aside["raw"]>=12 and benefit>=4)
    possible=int(min(aside["raw"],aside["bad"])>=5)
    power=int(possible and min(match,aside["margin"])>=2 and aside["repair"]>=4)
    return dict(extra=extra,versus_zero=vs_zero,auto_gain=benefit,correct=aside["correct"],
             direct=aside["raw"],miss=aside["bad"],repairs=aside["repair"],opportunities=aside["needed"],
             cross=match,rotated=aside["margin"],new_early=stop,old_print=change["stale"],
             lost=lost,retained=retention,safe=protected,improved=improved,both=possible,help=power,
             passed=retention*protected*improved*power)


def sum_up(examples,actions):
    assert len(examples)==len(actions)==COUNT
    rows=[]
    values=[]
    aggregate={}
    for event in EVENTS:
        held={}
        for arm in VARIANTS:
            for policy in POLICIES:
                group=[]
                for j,(x,y) in enumerate(zip(examples,actions,strict=True)):
                    ev=x["events"][event]
                    z=evaluate(x["opened"],ev,y[event],event,arm,policy)
                    group.append(dict(j=j,form=ev["form"],event=event,variant=arm,policy=policy,**z))
                held[arm,policy]=group
                ref=held["original",policy]
                m=dict(**describe(group),**comparable(group,ref))
                aggregate[event,arm,policy]=m
                values.append(dict(event=event,variant=arm,policy=policy,n=COUNT,**m))
                rows.extend(group)
        if event=="now":
            for a in VARIANTS:
                for k in POLICIES:
                    assert aggregate[event,a,k]==aggregate[event,"original",k]
    return dict(examples=rows,panels=values,verdict=[decision(aggregate)])
