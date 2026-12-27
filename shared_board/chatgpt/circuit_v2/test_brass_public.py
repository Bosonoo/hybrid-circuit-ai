"""Public BRASS controls. All vectors in the tables encode Boolean outcomes only."""
import hashlib,json,re,sys,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

GROUPS = dict(matrix=49152000, clocks=15360, alphabet=2621440, banks=248352, traces=427008)
RESTORE = {k:(k,) for k in ("clocks","alphabet","banks","traces")}
RESTORE.update(contacts=("clocks","alphabet","banks","traces"),matrix=("matrix",))
MIX = {"open":0, "combined":16, "m01":1, "m04":4, "m08":8, "m12":12, "m15":15}
ARMS = (*MIX,*RESTORE)
ENC = ("station","raw","stop","end","early","ties")
OLD = ("change","remember","stop","talk")


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def flags(values):
    assert set(values)<={0,1} and len(values)>0
    # Leading 'b' preserves the length and stops accidental conversion to a number.
    return "b"+"".join(str(int(x)) for x in values)


def unpack(row,k,n):
    b=row[k]
    assert re.fullmatch("b[01]{"+str(n)+"}",b)
    return list(map(int,b[1:]))


def grade(rows):
    sums,changes=[],[]
    groups=defaultdict(dict)
    for r in rows["scales"]:
        key=r["seed"]
        k=r["part"]
        assert k in GROUPS and k not in groups[key] and r["size"]==GROUPS[k]
        for f in ("old","new","delta"):
            assert math.isfinite(float(r[f])) and float(r[f])>=0
        assert abs(float(r["cosine"]))<1.0000001
        groups[key][k]=r
    for g in groups.values():
        assert set(g)==set(GROUPS) and sum(q["size"] for q in g.values())==52464160
    by={}
    for r in rows["runs"]:
        i=r["seed"]
        assert i in (1,2,3) and i not in by and i in groups
        assert r["peak"]<=13*2**29 and r["degrees"]<86 and r["paired"]==1
        assert r["endpoint"]!=r["initial"] and 0<float(r["seconds"])<14400
        by[i]=r
    assert set(by)==set(groups)
    panels=defaultdict(dict)
    first={}
    for r in rows["tasks"]:
        key=r["seed"],r["variation"]
        assert key[0] in by and key[1] in ARMS and key not in first
        if key[1] in ("open","combined"):
            assert r["writer"]==by[key[0]]["initial" if key[1]=="open" else "endpoint"]
        first[key]=r
    for r in rows["routes"]:
        key=r["seed"],r["variation"]
        assert key in first and r["form"] not in panels[key] and r["form"] in range(9)
        vv={k:unpack(r,k,114) for k in ENC}
        assert vv["end"]==[v*s for v,s in zip(vv["station"],vv["stop"],strict=True)]
        assert all(not (x and y) for x,y in zip(vv["early"],vv["station"],strict=True))
        panels[key][r["form"]]=vv
    assert set(panels)==set(first)=={(i,a) for i in by for a in ARMS}
    metrics={}
    for i in sorted(by):
        assert len({first[i,v]["writer"] for v in ARMS})==len(ARMS)
        for a in ARMS:
            p=panels[i,a]
            assert set(p)==set(range(9))
            t=first[i,a]
            old={k:unpack(t,"old_"+k,24) for k in OLD}
            everyday=unpack(t,"complete",192)
            unsafe=unpack(t,"unsafe",192)
            assert sum(unsafe)<=t["unwanted"]<=84
            assert not any(x and y for x,y in zip(everyday,unsafe,strict=True))
            routes=[p[j]["end"] for j in range(9)]
            n=list(map(sum,routes))
            shared=[int(all(x)) for x in zip(*routes[:7],strict=True)]
            allforms=[int(all(x)) for x in zip(*routes,strict=True)]
            metrics[i,a]={"original":routes[0],"short":sum(routes[1:7],[]),"long":sum(routes[7:],[]),
                          "allshort":shared,"allforms":allforms,"ordinary":everyday,
                          "safe":[1-x for x in unsafe],**old}
            short=int(n[0]>=103 and min(n[1:7])>=90)
            long=int(min(n[7:])>=90)
            valid=sum(shared)>=57
            known=first[i,"open"]
            baseline=first[i,"combined"]
            retain=int(sum(everyday)>=sum(unpack(known,"complete",192))-3 and
                       t["unwanted"]<=known["unwanted"] and
                       all(sum(old[k])>=sum(unpack(known,"old_"+k,24)) for k in OLD))
            gain=sum(everyday)-sum(unpack(baseline,"complete",192))
            joint=int(short and valid and retain and gain>=10)
            sums.append(dict(seed=i,variation=a,original=n[0],short=sum(n[1:7]),long=sum(n[7:]),
                intersection=sum(shared),allforms=sum(allforms),ordinary=sum(everyday),gain=gain,
                unwanted=t["unwanted"],blocked=t["blocked"],**{k:sum(v) for k,v in old.items()},
                short_gate=short,long_gate=long,retained=retain,lead=joint,full=joint*long))
    for (i,a),r in metrics.items():
        for base in ("open","combined"):
            if a==base:continue
            for k,data in r.items():
                x=metrics[i,base][k]
                d=[v-u for u,v in zip(x,data,strict=True)]
                changes.append(dict(seed=i,variation=a,control=base,metric=k,
                                    count=len(d),repairs=d.count(1),losses=d.count(-1),net=sum(d)))
    return {"summary":sums,"changes":changes}


def test():
    assert sum(GROUPS.values())==52464160 and len(ARMS)==13
    for n in (24,114,192):
        a=[j%2 for j in range(n)]
        assert unpack({"x":flags(a)},"x",n)==a
        for corrupt in (flags(a[:-1]),flags(a)+"0","0"+flags(a)[1:],"b2"+flags(a)[2:]):
            try:unpack({"x":corrupt},"x",n)
            except AssertionError:continue
            raise ValueError("invalid flag set accepted")
    data=dict(scales=[dict(seed=1,part=k,size=v,old=1,new=1,delta=1,cosine=.5) for k,v in GROUPS.items()],
              runs=[dict(seed=1,peak=1,degrees=1,paired=1,seconds=2,initial="open",endpoint="combined")],
              routes=[],tasks=[])
    for a in ARMS:
        n={"open":25,"combined":0,"m01":21}.get(a,22)
        data["tasks"].append(dict(seed=1,variation=a,writer=a,complete=flags([1]*n+[0]*(192-n)),
            unsafe=flags([0]*192),unwanted=0,blocked=0,**{"old_"+k:flags([0]*24) for k in OLD}))
        for j in range(9):
            # Seven high marginal scores can still have too small an intersection.
            y=[int(not (a=="m04" and 9*j<=q<9*j+9 or a=="m08" and j==8)) for q in range(114)]
            data["routes"].append(dict(seed=1,variation=a,form=j,station=flags(y),raw=flags(y),
                stop=flags([1]*114),end=flags(y),early=flags([0]*114),ties=flags([0]*114)))
    scores={r["variation"]:r for r in grade(data)["summary"]}
    assert not scores["m01"]["retained"] and not scores["m04"]["lead"]
    assert scores["m08"]["lead"] and not scores["m08"]["full"] and scores["m15"]["full"]
    print("BRASS pair checks, corrupt flags and three failed gate controls passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:
        t={k:list(table("brass",k)) for k in ("runs","scales","tasks","routes")}
        assert t["runs"]
        for name,values in grade(t).items():
            assert values==list(table("brass",name)),name
        print("BRASS",len(t["runs"]),"paired writers",len(t["tasks"]),"settings verified")
