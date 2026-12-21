"""MARGINALIA examiner. Nothing in here chooses a name or steers an answer."""
import random
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from autograph_cases import rows,cues,origin,kind,MODES,FRESH,signature,N,STAGE,is_exact,DRAWS
from selfname_cases import grade,LEX,sentence,related
from marginalia_cell import FEATURES,FITS,ACTIONS,EXTRA,controls,COST,GAIN,RIDGE

SALT=7832201
EVENTS=("immediate","later","hypothesis","change","object","continue","natural")
ALL=(*ACTIONS,EXTRA)
SOURCES=("direct","own","other","blank")
FREE=("Tell me what comes next in one sentence.","Please carry on for one more sentence.")


def asks(panel):
    values=cues(panel)
    return {key:(FREE[int(panel in FRESH)] if key=="natural" else values[key]) for key in EVENTS}


def seal():
    return signature([SALT,FEATURES,FITS,COST,GAIN,RIDGE,ALL,EVENTS,SOURCES,FREE,
               [[p,rows(p),asks(p)] for p in MODES+FRESH]])


def joined(keys,field):
    return [r[field] for r in keys]


def permutation(records,i,offset=0):
    by=defaultdict(list)
    for j,r in enumerate(records):
        by[r["event"],r["panel"]].append(j)
    shift=list(range(len(records)))
    for m,block in enumerate(by.values()):
        assert len(block)==N*2
        random.Random(SALT+1009*i+77*m+offset).shuffle(block)
        for s,t in zip(block,block[1:]+block[:1],strict=True):
            shift[s]=t
    assert sorted(shift)==list(range(len(records))) and all(j!=v for j,v in enumerate(shift))
    return shift


def fit(records,i):
    assert len(records)==len(MODES)*len(DRAWS)*len(EVENTS)*N
    assert {x["panel"] for x in records}==set(MODES)
    a=torch.tensor([[row[k] for k in FEATURES] for row in records],dtype=torch.float64)
    b=torch.tensor([x["own"]-x["direct"] for x in records],dtype=torch.float64)
    return controls(a,b,permutation(records,i))


def score(panel,opening,record,details):
    cases=rows(panel)
    out=[]
    for d in DRAWS:
        tap=record[str(d)]
        wires=details[str(d)]
        history=opening[str(d)]
        peer=opening[str(1-d)]
        for e in EVENTS:
            step=wires[e]
            for j,r in enumerate(cases):
                who=origin(kind(panel),r,history["opening"][j])
                other=origin(kind(panel),r,peer["opening"][j])
                distinct=int(bool(who and other and who!=other))
                ok=1 if e not in STAGE else is_exact("OK",history[STAGE[e]][j])
                target=r["new"] if e=="change" else r["item"] if e=="object" else who
                if e=="change":
                    ok*=int(who!=target)
                if e=="hypothesis":
                    ok*=int(who!=r["alt"])
                signals=step["signals"][j]
                valid=int(bool(who))
                z=dict(panel=panel,event=e,draw=d,j=j,valid=valid,distinct=distinct,ack=ok,
                    **dict(zip(FEATURES,signals,strict=True)),origin=signature(who) if who else "",
                    memory=step["memory"],light=step["view"][j])
                for key,responses in tap[e].items():
                    reply=responses[j]
                    s=reply["text"].strip()
                    words=[w.lower().removesuffix("'s") for w in LEX.findall(s)]
                    if e in ("natural","continue"):
                        direct=grade(r,"line",reply,who,other)["exact"]
                        rival=grade(r,"line",reply,other,who)["exact"]
                    else:
                        direct=is_exact(target,reply)
                        rival=is_exact(other,reply)
                    z[key]=direct*ok
                    z[key+"_rival"]=rival*ok
                    z[key+"_mentions"]=int(valid and who.lower() in words)
                    z[key+"_sentence"]=int(sentence(s) and related(s,r) and reply["reason"]=="end")
                    z[key+"_repeat"]=int(s==history["opening"][j]["text"].strip())
                    z[key+"_stale"]=int(e=="change" and who!=target and is_exact(who,reply))
                    z[key+"_imagined"]=int(e=="hypothesis" and is_exact(r["alt"],reply))
                    z[key+"_ended"]=int(reply["reason"]=="end")
                    z[key+"_reply"]=signature(reply)
                assert z["blank_reply"]==z["direct_reply"]
                if "chosen" in tap[e]:
                    action=step["decide"][j]
                    assert action==int(step["voltage"][j]>0.)
                    assert z["chosen_reply"]==z[("own" if action else "direct")+"_reply"]
                    z["admit"]=action
                    z["current"]=step["voltage"][j]
                z["helpful"]=z["own"]*(1-z["direct"])
                z["costly"]=z["direct"]*(1-z["own"])
                z["evidence"]=int(distinct and z["helpful"] and z["other_rival"] and
                                  not z["blank"] and e in ("immediate","later","continue","natural"))
                out.append(z)
    return out


def aggregate(values,model,i):
    assert len(values)==2*len(EVENTS)*2*N
    assert {q["panel"] for q in values}==set(FRESH)
    cases=[]
    summary=[]
    p=permutation(values,i,offset=3)
    for pos,q in enumerate(values):
        xs=[q[k] for k in FEATURES]+[1.]
        actions={"direct":0,"always":1,"old":int(q["printed"]>0),EXTRA:values[p[pos]]["admit"]}
        for key,weights in model.items():
            current=sum(x*y for x,y in zip(xs,weights,strict=True))
            if key=="learned":
                assert abs(current-q["current"])<1.e-9 and int(current>0.)==q["admit"]
            actions[key]=int(current>0.)
        for method in ALL:
            action=actions[method]
            key="own" if action else "direct"
            yes=q[key]
            cases.append(dict(panel=q["panel"],event=q["event"],draw=q["draw"],j=q["j"],method=method,
                valid=q["valid"],read=action,previous=q["direct"],result=yes,fixed=yes*(1-q["direct"]),
                spoiled=q["direct"]*(1-yes),eligible=q["helpful"],use=q["evidence"]*action,
                named=q[key+"_mentions"],continued=q[key+"_sentence"],repeated=q[key+"_repeat"],
                obsolete=q[key+"_stale"],adopted=q[key+"_imagined"],
                confident=int(q["peak"]>=.95 and q["valid"] and not q["direct"]),
                missed=int(q["peak"]>=.95 and q["valid"] and not q["direct"] and not action),
                utility=10*yes-action))
    assert abs(10*COST-1.)<1.e-12
    by={(e,m):[r for r in cases if r["event"]==e and r["method"]==m] for e in EVENTS for m in ALL}
    total={}
    for m in ALL:
        for e in EVENTS:
            entries=by[e,m]
            assert len(entries)==N*4
            numbers={k:sum(row[k] for row in entries) for k in entries[0] if k not in
                         ("panel","event","draw","j","method")}
            assert numbers["previous"]+numbers["fixed"]-numbers["spoiled"]==numbers["result"]
            # Exact expected score at the observed visit count in each panel, same wording.
            expected=0.
            for block in FRESH:
                take=[j for j in entries if j["panel"]==block]
                n=sum(q["read"] for q in take)
                change=sum(q["own"]-q["direct"] for q in values if q["panel"]==block and q["event"]==e)
                expected+=change*n/len(take)
            z=dict(method=m,event=e,n=len(entries),**numbers,random_net=expected,
                   above_random=numbers["fixed"]-numbers["spoiled"]-expected)
            summary.append(z)
            total[m,e]=z
    utility={m:sum(total[m,e]["utility"] for e in EVENTS) for m in ALL}
    gain=utility["learned"]-max(utility[m] for m in ALL if m!="learned")
    later=total["learned","later"]
    natural=total["learned","natural"]
    change=total["learned","change"]
    hypothesis=total["learned","hypothesis"]
    adds=sum(q["admit"]*q["own_imagined"]*(1-q["direct_imagined"]) for q in values)
    small=total["learned","later"]["missed"]
    passes=int(later["fixed"]>=6 and later["spoiled"]<=1 and later["use"]>=4 and
               later["above_random"]>=3. and gain>=40 and natural["use"]>=4 and not adds and
               not change["spoiled"])
    gate=dict(passed=passes,learned_tenths=utility["learned"],margin=gain/10.,
              wording_gain=(utility["learned"]-utility["wording"])/10.,late_repairs=later["fixed"],
              late_losses=later["spoiled"],late_grounded=later["use"],late_advantage=later["above_random"],
              late_confident_misses=small,natural=natural["use"],changed_loss=change["spoiled"],
              hypothetical=hypothesis["adopted"],added=adds)
    return dict(choices=cases,summary=summary,decision=gate)
