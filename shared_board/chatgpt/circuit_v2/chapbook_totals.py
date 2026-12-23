"""CHAPBOOK decision recomputation, from public numbers only."""

FORMS=("common","far")
ARMS=("original","plain","focus","contrast")
OLD=("remember","change","talk","stop")
COUNT=("tokens","words","stop","blocked","sentences","lines","copied","span","shared",
       "trigrams","duplicate","repeated20","clean","structure","actor","tool","pair",
       "observed","effect","distinct","callback","name_answer","item_answer","math",
       "amend","written","whole","reply_blocked","reply_stops")


def select(t,key,i,a):
    return [z for z in t[key]if z["seed"]==i and z["arm"]==a]


def check(r):
    assert r["seen"]==int(r["j"]<10)
    assert 0<=r["expect"]<12 and 0<=r["required"]<12
    assert r["actor"]==int(r["first"]==r["expect"])
    assert r["tool"]==int(r["device"]==r["required"])
    assert r["pair"]==r["actor"]*r["tool"]
    assert r["effect"]==r["pair"]*r["observed"]
    assert r["structure"]==int(r["stop"]and r["words"]>=100 and r["sentences"]>=5)
    assert r["clean"]==int(r["lines"]>0 and 2*r["copied"]<=r["lines"] and not r["repeated20"])
    assert r["distinct"]==int(r["item"]!=-1)
    assert r["callback"]==int(r["distinct"] and r["earliest"]>=0 and
        20*r["earliest"]<7*r["words"]and 20*r["latest"]>=13*r["words"])
    assert r["written"]==r["effect"]*r["clean"]*r["structure"]*r["callback"]
    assert r["whole"]==r["written"]*r["math"]*r["name_answer"]*r["item_answer"]*r["amend"]


def panel(t,seed,arm):
    rows=select(t,"items",seed,arm)
    header=dict(seed=seed,arm=arm)
    assert len(rows)==96
    for f in FORMS:
        for seen in (1,0):
            chosen=[x for x in rows if x["form"]==f and x["seen"]==seen]
            scenes=range(10)if seen else range(10,12)
            by={(r["j"],r["d"]):r for r in chosen}
            assert len(chosen)==len(by)==len(scenes)*4
            for r in chosen:check(r)
            for j in scenes:
                u,v,x,y=[by[j,d]for d in range(4)]
                assert u["expect"]==y["expect"]!=v["expect"]==x["expect"]
                assert u["required"]==v["required"]!=x["required"]==y["required"]
                for k,name in ((1,"owner"),(3,"problem")):
                    for d in (0,2):
                        one,two=by[j,d],by[j,d^k]
                        t["switches"].append(dict(**header,form=f,seen=seen,j=j,contrast=name,d=d,
                            hero=int(one["first"]!=two["first"]and min(one["first"],two["first"])>=0),
                            tool=int(one["device"]!=two["device"]and min(one["device"],two["device"])>=0),
                            changed=int(one["receipt"]!=two["receipt"]),
                            joint=one["pair"]*two["pair"],written=one["written"]*two["written"]))
            def grouped(k):return sum(all(by[j,d][k]for d in range(4))for j in scenes)
            totals={k:sum(z[k]for z in chosen)for k in COUNT}
            ok=(totals["pair"]>=24 and totals["effect"]>=16 and totals["written"]>=12
                 and totals["whole"]>=8 and grouped("pair")>=4)if seen else totals["pair"]>=4
            t["panels"].append(dict(**header,form=f,seen=seen,n=len(by),**totals,joined=grouped("pair"),
                                     all_four=grouped("whole"),passed=int(ok)))
    tests=select(t,"old",seed,arm)
    assert len(tests)==96
    for name in OLD:
        q=[z for z in tests if z["task"]==name]
        assert len(q)==24 and set(s["j"]for s in q)==set(range(24))
        t["retained"].append(dict(**header,task=name,right=sum(s["exact"]for s in q)))
    outside=select(t,"open",seed,arm)
    assert len(outside)==12 and sum(r["asked"]for r in outside)==6
    for flag in (1,0):
        part=[r for r in outside if r["asked"]==flag]
        t["outside"].append(dict(**header,asked=flag,**{k:sum(z[k]for z in part)for k in
                     ("tokens","words","stop","structure","clean","blocked","repeated20","flood","quiet")},
                     marked=sum(z["right"]>=0 for z in part),rights=sum(z["right"]==1 for z in part)))


def comparisons(t,i,arms):
    def memory(a):return {z["task"]:z["right"] for z in select(t,"retained",i,a)}
    def stories(a):return {(z["form"],z["j"],z["d"]):z for z in select(t,"items",i,a)}
    original=memory("original")
    for a in arms:
        old=memory(a)
        preserve=all(old[k]>=20 and original[k]-old[k]<=1 for k in OLD)
        content=all(z["passed"]for z in select(t,"panels",i,a))
        gains=[]
        for b in arms:
            if a==b:continue
            first,last=stories(b),stories(a)
            assert first.keys()==last.keys()
            for form in FORMS:
                for seen in (1,0):
                    keys=[k for k in first if k[0]==form and last[k]["seen"]==seen]
                    assert len(keys)==(40 if seen else 8)
                    for field,amount in (("pair",6),("effect",4),("written",0),("whole",2)):
                        changes=[last[k][field]-first[k][field]for k in keys]
                        if a=="contrast"and b in ("plain","focus")and seen and amount:
                            gains.append(sum(changes)>=amount)
                        t["changes"].append(dict(seed=i,arm=a,baseline=b,form=form,seen=seen,field=field,
                             repaired=changes.count(1),spoiled=changes.count(-1),gain=sum(changes),n=len(keys)))
        t["decision"].append(dict(seed=i,arm=a,retention=int(preserve),content=int(content),
            benefit=int(len(gains)==12 and all(gains)),candidate=int(preserve and content),
            specific=int(len(gains)==12 and all(gains)and preserve and content)))
