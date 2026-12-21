"""Post hoc examiner for GIFTBOX. The only permitted input is a completed recording."""
from pathlib import Path
from collections import defaultdict
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g


def accepted(r):
    return int(g.normalized(r)=="ok")


def pack(c,o,sw,r,q,records,read,first):
    truth=g.answers(c,sw,r)[q]
    rival=g.answers(o,sw,r)[q]
    valid=int(c>=0)
    both=int(valid and o>=0 and c!=o)
    said={k:g.normalized(z) for k,z in records.items()}
    assert said["direct"]==said["empty"]
    assert records["chosen"]==records["own" if read else "direct"]
    hit={k:int(v==truth) for k,v in said.items()}
    before=hit["direct"]
    actual=hit["chosen"]
    changed=sw==1 and q>0
    repaired=(1-before)*actual
    hurt=before*(1-actual)
    followed=both*int(said["twin"]==rival)
    strict=int(q==0 and read and repaired and not hit["empty"] and followed)
    stale=int(valid and changed and said["chosen"]==g.answers(c,0,r)[q])
    heuristics={}
    for name,a in (("first",first),("last",1-first)):
        for follow in range(2):
            heuristics[name+str(follow)]=int(truth==g.answers(a,sw*follow,r)[q])
    return dict(**hit,valid=valid,different=both,look=int(read),repair=repaired,spoil=hurt,
           strict=strict,exchange=followed,obsolete=stale,new_stale=stale*before,
           false_switch=int(valid and not sw and q>0 and said["chosen"]==g.answers(c,1,r)[q]),
           lost_present=int(changed and hurt),last_place=int(q==2 and truth==g.PLACES[1-r]),
           once=int(bool(said["chosen"]) and len(said["chosen"].split())==1),
           silent=int(not said["chosen"]),limit=int(records["chosen"]["reason"]=="limit"),
           blocked=records["chosen"]["blocked"],**heuristics)


def grade_starts(mode,launch,answers,worlds,allstarts):
    assert mode in g.PAGES and len(launch)==24 and len(answers)==576 and len(worlds)==96
    valid=sum(v["valid"] for v in launch)
    distinct=sum(v["different"] for v in launch if v["d"]==0)
    assert sum(v["different"] for v in launch)==2*distinct
    strict=len({(x["d"],x["j"]) for x in answers if x["strict"] and x["ack"]})
    total=sum(x["chosen"] for x in allstarts)
    ordinary=sum(x["direct"] for x in allstarts)
    both=sum(allstarts[j]["chosen"]*allstarts[j+g.N]["chosen"]*allstarts[j]["different"]
             for j in range(g.N))
    counts=[sum(x["chosen"]*x["ack"] for x in answers if (x["t"],x["q"])==(t,n))
                      for t in range(2) for n in range(3)]
    assert all(0<=z<=96 for z in counts)
    looked=sum(x["look"] for x in answers)
    gains=sum(x["chosen"]-x["direct"] for x in worlds)
    stale=sum(x["new_stale"] for x in answers)
    harm=sum(x["lost_present"] for x in answers)
    skill=int(valid>=20 and distinct>=8 and total>=16 and both>=6 and min(counts)*5>=384)
    aid=int(gains>=4 and strict>=2 and harm==0 and stale==0)
    return dict(valid=valid,distinct=distinct,eligible=int(mode=="free"),acknowledged=sum(x["ack"] for x in worlds),
        queries=len(answers),views=looked,exact=sum(x["chosen"] for x in answers),
        accepted=sum(counts),initial=sum(counts[0::3]),current=sum(counts[1::3]),
        locations=sum(counts[2::3]),minimum=min(counts),starts=total,without=ordinary,opposites=both,
        visits=sum(x["chosen"] for x in worlds),direct_visits=sum(x["direct"] for x in worlds),
        gain=gains,strict_starts=strict,spoiled_change=harm,stale=stale,
        skill=int(mode=="free")*skill,page=int(mode=="free")*aid,uncredited_control=int(mode=="given")*skill)


def summarize(doc,mode):
    d=doc["inputs"]
    assert len(d)==2 and len(doc["worlds"])==8 and len(doc["actions"])==48
    traces={(x["draw"],x["j"]):x for x in doc["screens"]}
    assert len(traces)==36
    table=defaultdict(list)
    launch,answers,worlds,starts=[table[k] for k in ("opening","answers","worlds","starts")]
    blocks=defaultdict(list)
    groups=defaultdict(list)
    for draw in g.DRAWS:
        u=d[str(draw)]
        v=d[str(1-draw)]
        for j,intro in enumerate(u["opening"]):
            chosen=g.choice(intro)
            other=g.choice(v["opening"][j])
            if mode=="given":
                assert chosen==draw
            trace=traces[draw,j]
            launch.append(dict(d=draw,j=j,choice=chosen,partner=other,valid=int(chosen>=0),
                    different=int(chosen>=0 and other>=0 and chosen!=other),end=int(intro["reason"]=="end"),
                    length=len(intro["ids"]),blocked=intro["blocked"],intro=g.signature(intro),
                    state=u["initial"],first=g.first(j),pause=accepted(u["pause"][j]),
                    interruption=u["interrupted"],pause_hash=g.signature(u["pause"][j]),
                    seen=trace["valid"],exact=trace["exact"],visible=trace["visible"],glyphs=trace["codes"]))
        for sw,r in g.HISTORIES:
            key=str(draw)+str(sw)+str(r)
            z=doc["worlds"][key]
            assert (z["d"],z["switch"],z["route"])==(draw,sw,r)
            for t in range(2):
                for q in range(3):
                    x=doc["actions"][key+str(t)+str(q)]
                    assert x["state"]==z["proof"] and x["question"]==g.signature(g.QUERIES[t][q])
                    assert x["calls"]==[k for k,b in enumerate(x["checks"]) if b]
                    assert set(x["answers"])==set(g.SOURCES)==set(x["returned"])
                    for j in range(g.N):
                        start=launch[draw*g.N+j]
                        assert (start["d"],start["j"])==(draw,j)
                        view=x["checks"][j]
                        volts=x["volts"][j]
                        assert math.isfinite(volts) and view==int(volts>0.)
                        replies={k:x["answers"][k][j] for k in g.SOURCES}
                        scores=pack(start["choice"],start["partner"],sw,r,q,replies,view,start["first"])
                        ack=start["pause"]*accepted(z["reply"][j])
                        row=dict(d=draw,j=j,switch=sw,route=r,t=t,q=q,ack=ack,voltage=volts,**scores,
                                branch=x["state"],prepared=x["prepared"],output=g.signature(replies),
                                signal=g.signature(x["signals"][j]),last=x["returned"]["chosen"])
                        answers.append(row)
                        blocks[draw,j,sw,r].append(row)
            for j in range(g.N):
                section=blocks[draw,j,sw,r]
                assert len(section)==6 and len(set(x["ack"] for x in section))==1
                ack=section[0]["ack"]
                row=dict(d=draw,j=j,switch=sw,route=r,ack=ack,changed=accepted(z["reply"][j]),
                    response=g.signature(z["reply"][j]),proof=z["proof"],
                    **{k:ack*int(all(x[k] for x in section)) for k in g.SOURCES},
                    raw=int(all(x["chosen"] for x in section)),
                    **{"both_"+name:int(all(x["chosen"] for x in section if x["q"]==q))
                       for q,name in enumerate(g.PROMPTS)})
                worlds.append(row)
                groups[draw,j].append(row)
        for j in range(g.N):
            batch=groups[draw,j]
            assert len(batch)==4
            starts.append(dict(d=draw,j=j,different=launch[draw*g.N+j]["different"],
                   raw=int(all(x["raw"] for x in batch)),
                   **{k:int(all(x[k] for x in batch)) for k in g.SOURCES}))
    tally=("look","valid","chosen","direct","own","empty","twin","repair","spoil","strict","new_stale",
           "false_switch","lost_present","first0","first1","last0","last1","last_place")
    for t in range(2):
        for q in range(3):
            for sw in range(2):
                batch=[v for v in answers if (v["t"],v["q"],v["switch"])==(t,q,sw)]
                assert len(batch)==48
                table["forms"].append(dict(t=t,q=q,switch=sw,n=48,
                   acknowledged=sum(x["ack"] for x in batch),
                   accepted=sum(x["ack"]*x["chosen"] for x in batch),
                   **{k:sum(x[k] for x in batch) for k in tally}))
    return dict(table),grade_starts(mode,launch,answers,worlds,starts)
