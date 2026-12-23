"""RELAYTIMER. Arithmetic on released scores. No checkpoint or text required."""
from collections import Counter,defaultdict
from fractions import Fraction

FULL=("familiar","account","question","both")
OTHER=("common","novel","challenge","location")
ARMS=("before","fixed","timed","blind","gru","pooled")
KINDS=("job","tool","effect")


def score(t,i):
    cases={r["j"]:r for r in t["items"]if r["seed"]==i}
    assert len(cases)==5856
    values=defaultdict(dict)
    for z in t["calls"]:
        if z["seed"]!=i:continue
        a=z["arm"]
        assert a in ARMS and z["j"]not in values[a]
        assert z["ok"]==int(z["issued"]==cases[z["j"]]["gold"])
        assert z["d"]==0 if a=="gru"else 1<=z["d"]<=8
        if a=="timed":
            assert 0<=z["mask"]<=255 and ((z["mask"]>>(z["d"]-1))&1)==z["ok"]
        else:assert z["mask"]==-1
        values[a][z["j"]]=z
    lookup={}
    for p in FULL+OTHER:
        entries=[r for r in cases.values()if r["panel"]==p]
        idx=[r["j"]for r in entries]
        n=len(entries)
        assert n==(1152 if p in FULL else dict(common=288,novel=288,challenge=96,location=576)[p])
        partitions=defaultdict(list)
        together=defaultdict(list)
        twins=defaultdict(dict)
        for r in entries:
            assert r["kind"]in KINDS
            k=r["j"]
            partitions[r["kind"]].append(k)
            together[r["group"]].append(k)
            pair=twins[r["group"],r["world"],r["kind"]]
            assert r["route"]not in pair
            pair[r["route"]]=k
        assert all(len(v)==n//3 for v in partitions.values())
        assert all(len(v)==(48 if p in FULL else 24 if p=="location"else 12)for v in together.values())
        if p in FULL:
            assert len(twins)==576 and all(set(z)=={0,1}for z in twins.values())
        for arm in ARMS+tuple("at"+str(d)for d in range(1,9)):
            mode=arm.startswith("at")
            use="timed" if mode else arm
            if use not in values:continue
            source=values[use]
            assert len(source)==5856
            def depth(k):return int(arm[2:])if mode else source[k]["d"]
            def outcome(k):return (source[k]["mask"]>>(depth(k)-1))&1 if mode else source[k]["ok"]
            log=dict(seed=i,panel=p,arm=arm,n=n,right=sum(outcome(j)for j in idx),
                     groups=len(together),whole=sum(all(map(outcome,v))for v in together.values()),
                     calls=sum(map(depth,idx)),**{k:sum(map(outcome,v))for k,v in partitions.items()})
            for d in range(1,9):log["d"+str(d)]=sum(depth(j)==d for j in idx)
            for name,route in (("direct",0),("indirect",1)):
                log[name]=sum(outcome(k)for k in idx if cases[k]["route"]==route) if p in FULL else -1
            if p in FULL:
                log.update(pairs=sum(outcome(z[0])*outcome(z[1])for z in twins.values()),
                           longer=sum(depth(z[1])>depth(z[0])for z in twins.values()),
                           shorter=sum(depth(z[1])<depth(z[0])for z in twins.values()))
                log["changed"]=log["longer"]+log["shorter"]
            else:log.update(pairs=-1,longer=-1,shorter=-1,changed=-1)
            t["panels"].append(log)
            lookup[p,arm]=log
        if "timed"not in values:continue
        paths=values["timed"]
        valid=lambda k,d:(paths[k]["mask"]>>(d-1))&1
        now=lambda k:valid(k,paths[k]["d"])
        same=lambda k:valid(k,2)
        ref=lookup[p,"at2"]
        live=lookup[p,"timed"]
        shifted=Fraction(0)
        for v in partitions.values():
            num=0
            counts=Counter(paths[k]["d"]for k in v)
            for j in v:
                num+=sum(c*valid(j,d)for d,c in counts.items())-now(j)
            shifted+=Fraction(num,len(v)-1)
        gain=sum(now(j)and not same(j)for j in idx)
        loss=sum(same(j)and not now(j)for j in idx)
        assert live["right"]-ref["right"]==gain-loss
        saving=gain-loss>=-2 and live["calls"]*100<=85*ref["calls"]
        cost=(gain-loss>=24 or saving)
        beyond=live["right"]-shifted>=24 and live["changed"]>=144 and p in FULL
        pairs=lambda v,method:all(method(k)for k in v.values())
        t["within"].append(dict(seed=i,panel=p,arms=8,shift_sum=shifted.numerator,
             shift_n=shifted.denominator,repair=gain,spoil=loss,
             pair_gain=sum(pairs(z,now)and not pairs(z,same)for z in twins.values())if p in FULL else -1,
             pair_loss=sum(pairs(z,same)and not pairs(z,now)for z in twins.values())if p in FULL else -1,
             reachable=sum(paths[j]["mask"]!=0 for j in idx),best=max(lookup[p,"at"+str(d)]["right"]for d in range(1,9)),
             saving=int(saving),routing=int(beyond),timing=int(cost and beyond)))
    if not all(a in values for a in ARMS):return
    r=lambda p:lookup[p,"timed"]
    right=lambda p,a:lookup[p,a]["right"]
    def both(p,k):return min(r(p)["direct"],r(p)["indirect"])*10>=k*576
    whole=min(r(p)["whole"]for p in FULL)>=12
    memory=min(r(p)["right"]-right(p,"pooled")for p in FULL)>=100
    protect=all(100*(right(p,"before")-r(p)["right"])<=2*r(p)["n"]for p in OTHER[:3])
    timing=sum(z["timing"]for z in t["within"]if z["seed"]==i and z["panel"]in ("familiar","both"))==2
    score=both("familiar",9)and both("both",8)and r("location")["right"]*10>=8*576
    t["decision"].append(dict(seed=i,accuracy=int(score),groups=int(whole),protected=int(protect),
             memory=int(memory),reasoning=int(timing),passed=int(score and whole and protect and memory and timing)))
