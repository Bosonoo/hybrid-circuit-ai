"""Recount the complete WICKER assignment test from independent response records."""

FORMS=("common","novel","far","gaps","reverse")
ARMS=("links","pool","gru")
MODES=("ordinary","sham","no_links","owner","usable")
ROLES=("job","item","signal")


def counts(rows):
    # Each exam supplies four identical facts, once for each later request.
    want={(j,d,q)for j in range(24)for d in range(4)for q in range(4)}
    z={(v["j"],v["d"],v["q"]):v for v in rows}
    assert len(z)==len(rows)==len(want)and z.keys()==want
    def ok(j,d,key="exact"):
        return all(z[j,d,q][key]for q in range(4))
    def pair(key):return sum(ok(j,d,key) and ok(j,d^2,key)for j in range(24)for d in range(2))
    def switch(key):return sum(ok(j,d,key) and ok(j,d^1,key)for j in range(24)for d in (0,2))
    def worlds(key):return sum(ok(j,d,key)for j in range(24)for d in range(4))
    def group(key):return sum(all(ok(j,d,key)for d in range(4))for j in range(24))
    def total(key):return sum(v[key]for v in rows)
    return dict(questions=len(rows),record=total("exact"),roles=total("job"),tools=total("item"),
                signals=total("signal"),n=96,jobs=worlds("job"),items=worlds("item"),
                effects=worlds("signal"),worlds=worlds("exact"),owner_pairs=pair("job"),
                pair_item=pair("combined"),pairs=pair("exact"),both=switch("exact"),
                groups=group("exact"),recipient=worlds("recipient"),tie=total("ties"),
                story=sum(v["exact"]for v in rows if v["q"]==0),
                asked=sum(v[ROLES[v["q"]-1]]for v in rows if v["q"]>0))


def mark(x,target,recipient):
    correct=[int(x[a]==b and x[a+"_tie"]==0)for a,b in zip(ROLES,target,strict=True)]
    return dict(job=correct[0],item=correct[1],signal=correct[2],exact=int(all(correct)),
                combined=correct[0]*correct[1],ties=sum(x[s+"_tie"]for s in ROLES),
                recipient=int(all(x[s]==y and not x[s+"_tie"]for s,y in zip(ROLES,recipient,strict=True))))


def summary(t,i,arms):
    rows=[z for z in t["answers"]if z["seed"]==i]
    tabs={}
    for a in arms:
        for p in FORMS:
            for k in (MODES if a!="gru"else MODES[:1]):
                v=[x for x in rows if x["arm"]==a and x["panel"]==p and x["mode"]==k]
                data=counts(v)
                if k=="sham":assert data==tabs[a,p,"ordinary"]
                tabs[a,p,k]=data
                t["panels"].append(dict(seed=i,arm=a,panel=p,mode=k,**data))
    if set(arms)!=set(ARMS):return
    quality=mechanism=comparative=True
    for p in FORMS:
        r,u,g=[tabs[a,p,"ordinary"]for a in ARMS]
        owner=tabs["links",p,"owner"]
        query=tabs["links",p,"usable"]
        good=r["worlds"]>=80 and r["owner_pairs"]>=38 and r["groups"]>=16
        pair=r["owner_pairs"]-u["owner_pairs"]
        effect=pair>=12 and owner["pair_item"]>=35
        lead=r["groups"]-g["groups"]
        if p!="reverse":
            quality&=good
            mechanism&=effect
            if p!="common":comparative&=lead>=5
        t["comparisons"].append(dict(seed=i,panel=p,worlds=r["worlds"],owner_pairs=r["owner_pairs"],
           groups=r["groups"],gain=pair,donor=owner["pair_item"],query=query["both"],gru_groups=g["groups"],
           delta=lead,ability=int(good),specific=int(effect),lead=int(lead>=5)))
    t["decision"].append(dict(seed=i,ability=int(quality),specific=int(mechanism),
         lead=int(comparative),passed=int(quality and mechanism),comparison=int(quality and mechanism and comparative)))
