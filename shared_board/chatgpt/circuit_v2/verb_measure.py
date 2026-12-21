"""VERB. Paired count changes and source mistakes. No answer supplied to the writer."""
from verb_cases import EVENTS,TRIALS,VERBS,GROUPS


def conclusions(charges,answers):
    observations={}
    for r in charges:
        k=r["policy"],r["group"],r["form"],r["verb"],r["j"]
        assert k not in observations
        assert r["active"]==int(r["mix"]>0.)
        observations[k]=r
    controls=sorted({k[0] for k in observations})
    assert len(charges)==len(controls)*36*12
    counts=[]
    for method in controls:
        for group in GROUPS:
            for v in VERBS:
                for label,templates in (("original",(0,)),("extra",(1,2,3))):
                    a=[observations[method,group,n,v,j] for n in templates for j in range(12)]
                    b=[observations[method,group,n,"Name",j] for n in templates for j in range(12)]
                    n=len(a)
                    used=sum(r["active"] for r in a)
                    f=used if group!="page" else n-used
                    saved=sum((1-x["active"])*y["active"] for x,y in zip(a,b,strict=True))
                    lost=sum(x["active"]*(1-y["active"]) for x,y in zip(a,b,strict=True))
                    assert saved-lost==sum(x["active"] for x in b)-used
                    counts.append(dict(policy=method,group=group,verb=v,panel=label,n=n,
                           active=used,wrong=f,lower=saved,higher=lost,drop=saved-lost,
                           mean=sum(r["mix"] for r in a)/n,passed=int(10*f<=n)))
    trials={}
    for r in answers:
        keys=r["event"],r["j"],r["verb"],r["gate"]
        assert keys not in trials
        trials[keys]=r
    assert len(answers)==len(EVENTS)*len(TRIALS)*12
    result=[]
    for v,donor in TRIALS:
        for history in (*EVENTS,"both"):
            keys=[(e,j) for e in EVENTS if history in (e,"both") for j in range(12)]
            changed=[trials[e,j,v,donor] for e,j in keys]
            prior=[trials[e,j,v,v] for e,j in keys]
            restored=sum(r["object"]*(1-b["object"]) for r,b in zip(changed,prior,strict=True))
            spoiled=sum((1-r["object"])*b["object"] for r,b in zip(changed,prior,strict=True))
            flips=sum(r["reply"]!=b["reply"] for r,b in zip(changed,prior,strict=True))
            sums={k:sum(r[k] for r in changed) for k in ("object","printed","ended","first",
                                      "person","active","requested","alternate","blocked")}
            result.append(dict(event=history,verb=v,gate=donor,n=len(keys),**sums,
                         changes=flips,repairs=restored,lost=spoiled,net=restored-spoiled))
    def count(verb,label):
        return next(r["drop"] for r in counts if (r["panel"],r["verb"],r["policy"],r["group"])==
                        (label,verb,"mixed","object"))
    def use(v,d):
        return next(r for r in result if (r["verb"],r["gate"],r["event"])==(v,d,"both"))
    first=count("Give","original")
    additional=count("Give","extra")
    other=count("List","extra")
    increase=use("Name","Give")["net"]
    reverse=use("Give","Name")["lost"]
    effect=int(first>=8 and min(additional,other)>=9 and increase>=8)
    verdict=dict(first=first,give=additional,list_drop=other,recovered=increase,reversed=reverse,
        without=use("Name","off")["net"],causal=effect,both=effect*int(reverse>=4),
        general=int(all(r["passed"] for r in counts if r["policy"]=="mixed" and r["panel"]=="extra")))
    return dict(panels=counts,histories=result,verdict=[verdict])
