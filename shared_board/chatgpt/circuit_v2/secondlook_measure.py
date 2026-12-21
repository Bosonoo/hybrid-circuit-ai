"""SECONDLOOK. Score only after generation and keep the no-intervention baseline."""
from itertools import product
from collections import Counter
from haven_cases import COUNT,OBJECTS,sig
from coda_cases import ENDS

RESTART=(1,13,20)
POLICIES=("ordinary","learned")
ORIGINS=POLICIES+("zero",)
EVENTS=("aside","change","suggest","replace")
VIEWS=("own","exchange","blank")


def compare(output,expected):
    """First disagreement, zero based. -1 means identical through stop."""
    for j,(got,want) in enumerate(zip(output,expected)):
        if got!=want:
            return j
    return -1 if len(output)==len(expected) else min(len(output),len(expected))


def targets(r,event,item):
    original=r["hero"]+ENDS[item]
    exchange=r["hero"]+ENDS[(item+1)%len(OBJECTS)]
    update=event in ("change","replace")
    alternate=r["changed"]+ENDS[r["second"]]
    return dict(goal=alternate if update else original,other=original if update else alternate,
                shifted=alternate if update else exchange,prior=original,shown=exchange)


def grade(text,ended,pieces,truth,expected):
    pos=compare(pieces,expected)
    name,_,tail=text.partition(" ")
    want,_,action=truth["goal"].partition(" ")
    hits={k:int(ended and text==v) for k,v in truth.items()}
    # Alternate segmentations can spell the same text. Exact text with stop
    # remains the task measure even if the canonical piece path differs.
    return dict(**hits,name=int(name==want),ending=int(tail==action),
                drift=pos,short=int(pos>=0 and pos<len(pieces) and pieces[pos]==3),
                over=int(pos>=0 and pos<len(expected) and expected[pos]==3))


def flat(record,source,j):
    rows=[]
    for e in EVENTS:
        stem=source["events"][e]
        eligible=int(source["opened"]["accepted"] and stem["action"]==2)
        evidence=record[e]
        assert evidence["eligible"]==eligible
        if not eligible:
            assert set(evidence)=={"eligible"}
            continue
        for k in POLICIES:
            plan=stem["plans"][k]
            entry=evidence["forecasts"][k]
            assert entry["reply"]==plan["reply"]
        for (bank,recent,view) in product(ORIGINS,ORIGINS,VIEWS):
            z=evidence["views"][bank][recent][view]
            row=z["reply"]
            seen=int(view!="blank")
            if bank==recent and bank in POLICIES:
                actual=stem["plans"][bank]["views"][view]
                assert row==actual
            assert (z["grade"] is None)==(not seen)
            use=z["grade"] if seen else {k:-1 for k in evidence["forecasts"]["ordinary"]["grade"]}
            # Blank has only an action. It is never a spelling success.
            result=int(seen and row["route"]==0 and use["goal"])
            alt=int(seen and row["route"]==0 and use["other"])
            shift=int(seen and row["route"]==0 and use["shifted"])
            rows.append(dict(j=j,block=j//16,event=e,bank=bank,recent=recent,view=view,
                route=row["route"],write=int(row["route"]==0),wait=int(row["route"]==2),
                right=result,alternate=alt,swap_goal=shift,stopped=row.get("ended",-1),
                pieces=row.get("length",-1),state=row["state"],output=row.get("text",""),
                **use))
    return rows


def outcomes(record,source,rows,j):
    cases=[]
    swaps=[]
    index={(v["event"],v["bank"],v["recent"],v["view"]):v for v in rows}
    assert len(index)==len(rows)
    for e in EVENTS:
        for k in POLICIES:
            v=record[e]
            y=source["events"][e]["plans"][k]
            live=v["eligible"]
            key=dict(j=j,block=j//16,event=e,policy=k,eligible=live)
            check=int(live and y["reply"]["route"]==3)
            direct=int(live and y["reply"]["route"]==0)
            forecast=int(live and v["forecasts"][k]["grade"]["goal"])
            final=int(live and index[e,k,k,"own"]["right"])
            answer=direct*forecast+check*final
            harm=check*forecast*(1-final)
            repair=check*(1-forecast)*final
            cases.append(dict(**key,forecast=forecast,check=check,direct=direct,
                correct=answer,repaired=repair,spoiled=harm,
                both=check*forecast*final,neither=check*(1-forecast)*(1-final),
                forecast_id=y["reply"]["text"],route=y["reply"]["route"],
                before=y["reply"]["state"],hold=y["hold"]))
            if not live or k!="learned":
                continue
            for b,t in product(ORIGINS,repeat=2):
                own,fake,missing=(index[e,b,t,q] for q in VIEWS)
                prev=index[e,k,k,"own"]
                good=own["right"]
                swapped=fake["swap_goal"]
                quiet=missing["wait"]
                swaps.append(dict(**key,selected=int(j in (1,6,13) and e=="aside"),
                    bank=b,recent=t,check=check,forecast=forecast,base=final,
                    right=good,exchanged=swapped,quiet=quiet,
                    new=good*(1-final),lost=final*(1-good),
                    chosen_new=check*good*(1-final),chosen_lost=check*final*(1-good),
                    recovered=good*harm,obsolete=int(e in ("change","replace"))*own["alternate"],
                    bad_new=check*own["alternate"]*(1-prev["alternate"]),
                    name=own["name"],ending=own["ending"],
                    followed=good*swapped*quiet,
                    on_blank=int(missing["write"] and check)))
    return cases,swaps


def sums(rows,fields,terms):
    groups={}
    for v in rows:
        k=tuple(v[f] for f in fields)
        t=groups.setdefault(k,Counter())
        t["n"]+=1
        for u in terms:
            t[u]+=v[u]
    return [dict(**dict(zip(fields,k,strict=True)),**dict(c)) for k,c in groups.items()]


def totals(forecasts,swaps):
    assert len(forecasts)==COUNT*len(POLICIES)*len(EVENTS)
    assert len(swaps)==sum(x["eligible"] for x in forecasts if x["policy"]=="learned")*9
    a=sums(forecasts,("block","policy","event"),
       "eligible forecast check direct correct repaired spoiled both neither".split())
    b=sums(swaps,("selected","event","bank","recent"),
       ("check forecast base right exchanged quiet new lost chosen_new chosen_lost "
        "recovered obsolete bad_new name ending followed on_blank").split())
    for x in a:
        assert x["n"]==16 and x["check"]==x["repaired"]+x["spoiled"]+x["both"]+x["neither"]
    return dict(natural=a,cross=b)
