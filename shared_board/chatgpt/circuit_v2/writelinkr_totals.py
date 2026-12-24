"""Public, case-matched WRITELINKR comparison."""
from writelink_totals import select,table,compare,SETS,ARMS


def matched(t,prior,i):
    earlier=[z for z in prior["check"]if z["seed"]==i]
    new=[z for z in t["check"]if z["seed"]==i]
    if not new:return
    old,trial=earlier[0],new[0]
    assert {k:v for k,v in old.items()if k not in ("digest","settings")}=={
             k:v for k,v in trial.items()if k not in ("digest","settings")}
    for x in t["fits"]:
        if x["seed"]!=i:continue
        v=select(prior,"fits",i,x["arm"])
        if v:
            assert all(x[k]==v[0][k]for k in ("initial","params","parent"))
            assert x["trained"]!=v[0]["trained"]
    arms=[a for a in ARMS[1:]if select(t,"runs",i,a)]
    if not arms:return
    if select(prior,"runs",i,"linked"):
        # Add the validated original for the registered WRITELINK contrast.
        # Use a temporary copy so old studies keep sole ownership of these rows.
        mix={}
        for key in ("items","panels","skills"):
            mix[key]=list(t[key])+select(prior,key,i,"linked")
        for key in ("contrast","decision"):mix[key]=t[key]
        compare(mix,i,["linked"]+arms)
    for a in arms:
        previous=select(prior,"runs",i,a)
        if not previous:continue
        trial=select(t,"runs",i,a)[0]
        assert all(trial[k]==previous[0][k]for k in ("params","state","bank","deck","parent"))
        for name in SETS:
            index=lambda data:{(x["j"],x["d"]):x for x in select(data,"items",i,a)if x["form"]==name}
            x=index(t)
            orig=index(prior)
            assert x.keys()==orig.keys() and len(x)==48
            v=dict(seed=i,arm=a,form=name,same=sum(x[k]["fingerprint"]==orig[k]["fingerprint"]for k in x))
            for q in ("role","tool","event","name","complete","signal","structure","any_stem"):
                gain=sum(x[k][q]and not orig[k][q]for k in x)
                spoil=sum(orig[k][q]and not x[k][q]for k in x)
                v.update({q+"_gain":gain,q+"_lost":spoil,q:gain-spoil})
            t["signed"].append(v)
    both=[x for x in t["signed"]if x["seed"]==i and x["arm"]=="twice"and x["form"]=="return"]
    verdict=[x for x in t["decision"]if x["seed"]==i]
    if both and verdict:
        t["ready"].append(dict(seed=i,old=verdict[0]["passed"],gain=both[0]["event"],
                    passed=int(verdict[0]["passed"]and both[0]["event"]>=4)))
