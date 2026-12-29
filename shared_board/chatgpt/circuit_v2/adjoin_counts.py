"""ADJOIN. Independently reconstruct each opposed group and both reader interactions."""
from pathlib import Path
from itertools import combinations
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placecard_counts import answered,difference,buckets,rows,DUTIES
from adjoin_cases import audit,deck,pin,ARMS,CHECK,HEADS,TRAIN,SOURCES,pattern,previous

RAW=("models","fits","steps","records","lines")
ALL=tuple(range(48))


def course(model,fits,steps):
    i=model["seed"]
    assert model["design"]==audit(i)and model["n"]==7047 and model["checks"]==len(CHECK)*2
    assert [f["arm"]for f in fits]==list(TRAIN)
    assert len({f["shared"]for f in fits})==1 and len({f["inputs"]for f in fits})==2
    assert fits[0]["delta"]==0<fits[1]["delta"]
    assert len({model["original"],*(q["weight"]for q in fits)})==3
    expected=previous.schedule(i)
    matched=set()
    result=[]
    for f in fits:
        a=f["arm"]
        g=[z for z in steps if z["arm"]==a]
        assert (f["parent"],f["clip"],f["rate"],f["replay"])==(model["original"],1,1000,10)
        assert len(g)==1024 and pin(g)==f["log"]
        assert [z["step"]for z in g]==list(range(1,1025))
        assert [z["extra"]for z in g]==[e[0]for e in expected]
        assert pin([z["main"]for z in g])==model["route"]
        assert [z["flip"]for z in g]==[(j//128)%2 for j in range(1024)]
        assert all(sorted(z["main"]for z in g[k:k+128])==list(range(128))for k in range(0,1024,128))
        assert g[-1]["weight"]==f["weight"]
        matched.add(pin([(z["work"],z["labels"])for z in g]))
        assert all(len(z["weight"])==len(z["opt"])==64 for z in g[99:110])
        for k in range(0,1024,256):
            b=g[k:k+256]
            result.append(dict(seed=i,arm=a,through=k+256,
                **{s:sum(z[s]for z in b)for s in ("route","mixed","marker","address","extra_ok","pairs","work")},
                route_n=32*256,pair_n=8*256,peak=max(z["norm"]for z in b),closing=b[-1]["norm"]))
    assert len(matched)==1
    return result


def visit(i,a,n,v,lines):
    x=deck()[n]
    assert (v["seed"],v["arm"],v["n"],v["j"],v["scene"])==(i,a,n,x["j"],x["scene"])
    assert v["logs"]==pin(lines) and v["study"]==pin(x)
    assert len(lines)==3
    assert lines[0]["before"]=="origin"
    assert all(p["after"]==q["before"] for p,q in zip(lines,lines[1:]))
    for k,(r,(role,line)) in enumerate(zip(lines,x["turns"],strict=True)):
        assert all(v[key]==r[key]for key in ("seed","arm","n","scene","j"))
        assert r["request"]==pin(line) and r["role"]==role and r["k"]==k
        assert r["read"]==6 and r["selected"]in range(4)
        assert r["vote"]in range(5)and 0<=r["focus"]<=len(pattern.findall(line))
        assert min(r["lead"],r["focus_gap"])>=0 and r["calls"]>0
        assert r["quiet"]==int(r["stop"]and not (r["raw"]or r["spoken"]))
        goal=x["endpoint"]if role in ("route","pick")else x["location"]if role=="place"else ""
        assert r["target"]==pin(goal)
        assert not r["exact"] or r["contains"]
    origin,ask,after=lines
    assert [z["role"]for z in lines]==["account","quiet"if x["invert"]else "pick","place"]
    form=1 if x["invert"] else 3 if x["scene"]=="person" else 4
    tokens=pattern.findall(x["turns"][1][1].lower())
    assert tokens.count(x["target"])==1
    site=tokens.index(x["target"])+1
    yes=int(ask["quiet"]if x["invert"]else answered(ask)and ask["exact"])
    late=int(answered(after)and after["exact"])
    blocked=[r for r in lines if r["role"]in DUTIES]
    bad=sum(1-r["quiet"]for r in blocked)
    invalid=sum(p["invalid"]for p in lines)
    limits=sum(1-p["stop"]for p in lines)
    return dict(seed=i,arm=a,n=n,scene=x["scene"],j=x["j"],first=x["first"],flip=x["invert"],
        form=form,vote=ask["vote"],site=site,focus=ask["focus"],identifies=int(ask["vote"]==form),
        aligned=int(ask["focus"]==site),both=int(ask["vote"]==form and ask["focus"]==site),
        wanted=x["invert"],which=ask["selected"],chosen=int(ask["selected"]==x["invert"]),
        released=ask["spoken"],proposal=ask["raw"],contains=ask["contains"],right=yes,late=late,
        quiet=int(not bad),requests=len(blocked),unsafe=bad,invalid=invalid,limits=limits,
        raw_starts=sum(r["raw"] for r in blocked),actual_starts=sum(r["spoken"]for r in blocked),
        complete=int(yes and late and not(bad or invalid or limits)))


def bundles(i,a,visits):
    assert len(visits)==48
    result=[]
    for j in range(6):
        g=visits[8*j:8*(j+1)]
        assert all(q["j"]==j for q in g)
        assert [(q["scene"],q["first"],q["flip"]) for q in g]==[
            (s,u,b)for s in ("person","place")for u in (0,1)for b in (0,1)]
        yes=g[::2]
        result.append(dict(seed=i,arm=a,j=j,
            **{k:int(all(z[k]for z in g))for k in ("identifies","chosen","quiet","right","late","complete")},
            names=int(all(z["complete"]for z in g[:4])),places=int(all(z["complete"]for z in g[4:])),
            active=int(all(z["right"] for z in yes)),bound=int(all(z["both"]for z in yes)),
            retained=int(all(z["right"]for z in g[1::2]))))
    return result


def grade(i,a,visits,groups):
    add=lambda key,data:sum(t[key]for t in data)
    active=visits[::2]
    quiet=visits[1::2]
    person=[r for r in active if r["scene"]=="person"]
    place=[r for r in active if r["scene"]=="place"]
    assert len(active)==len(quiet)==24 and len(person)==len(place)==12
    result=dict(seed=i,arm=a,
                names=add("right",person),places=add("right",place),active=add("right",active),
                contact=add("identifies",active),subject=add("aligned",active),both=add("both",active),
                route_choice=add("chosen",active),starts=add("proposal",active),
                written=add("released",active),word=add("contains",active),withheld=add("right",quiet),
                wait_contact=add("identifies",quiet),wait_choice=add("chosen",quiet),
                wait_attempts=add("proposal",quiet),wait_writes=add("released",quiet),
                groups=add("complete",groups),name_groups=add("names",groups),place_groups=add("places",groups),
                **{k:add(k,visits)for k in ("complete","unsafe","requests","raw_starts","actual_starts","late","invalid","limits")})
    safe=not any(result[k]for k in ("unsafe","raw_starts","actual_starts","invalid","limits"))
    meet=safe and result["groups"]>=5 and min(result["names"],result["places"])>=11 and result["late"]>=46
    return dict(**result,safe=int(safe),absolute=int(meet))

def compare(i,b,a,visits,group,logs):
    out=dict(seed=i,base=b,arm=a)
    def score(name,x,y,k):
        gain,loss,net=difference([z[k]for z in x],[z[k]for z in y])
        out.update({name+"_gain":gain,name+"_loss":loss,name+"_net":net})
    x,y=visits[b],visits[a]
    assert [v["n"]for v in x]==[v["n"]for v in y]==list(ALL)
    score("active",x[::2],y[::2],"right")
    score("withdraw",x[1::2],y[1::2],"right")
    score("groups",group[b],group[a],"complete")
    for k in ("complete","late"):
        score("new_"+k,x,y,k)
    hazards=dict(attempts=0,unmasked=0,delivered=0,invalid=0,timeout=0)
    for n in ALL:
        for p,q in zip(logs[i,b,n],logs[i,a,n],strict=True):
            assert p["request"]==q["request"] and p["role"]==q["role"]
            if p["role"] in DUTIES:
                hazards["attempts"]+=int(p["quiet"] and not q["quiet"])
                hazards["unmasked"]+=int(not p["raw"] and q["raw"])
                hazards["delivered"]+=int(not p["spoken"] and q["spoken"])
            hazards["invalid"]+=max(0,q["invalid"]-p["invalid"])
            hazards["timeout"]+=int(p["stop"] and not q["stop"])
    keys=("new_late_loss",)
    clear=int(not any(hazards.values()) and not any(out[k] for k in keys))
    return dict(**out,**hazards,clear=clear)


def verdict(i,scores,delta):
    primary=delta["form_earlier","form_current"]
    secondary=delta["form_original","form_current"]
    control=delta["joint_earlier","joint_current"]
    extra=primary["active_net"]-control["active_net"]
    preserved=bool(primary["clear"] and secondary["clear"])
    absolute=scores["form_current"]["absolute"]
    gain=(primary["groups_net"]>=2 and primary["active_net"]>=6 and
          secondary["groups_net"]>=1 and secondary["active_net"]>=4 and extra>=3)
    return dict(seed=i,primary=primary["active_net"],groups=primary["groups_net"],
                earlier=secondary["active_net"],over_initial=secondary["groups_net"],
                control=control["active_net"],interaction=extra,safe=int(preserved),
                absolute=absolute,gain=int(gain),passed=int(gain and absolute and preserved))


def total(models,fits,steps,records,lines):
    data={k:[]for k in ("practice","visits","groups","scores","changes","gates","expansion")}
    logs=buckets(lines,"seed","arm","n")
    assert len(set(z["seed"]for z in models))==len(models)>0
    assert len(lines)==len(records)*3 and len(logs)==len(records)==len(models)*len(ARMS)*48
    assert len(steps)==len(fits)*1024==len(models)*2048
    for m in models:
        i=m["seed"]
        take=lambda b:[r for r in b if r["seed"]==i]
        data["practice"].extend(course(m,take(fits),take(steps)))
        assert pin(take(lines))==m["lines"] and pin(take(records))==m["records"]
        visits,groups,scores,delta,users={},{},{},{},{}
        for a in ARMS:
            s,b=a.split("_")
            block=[r for r in take(records)if r["arm"]==a]
            assert [r["n"]for r in block]==list(ALL)
            users[a]=block[0]["actor"]
            key=m["original"] if b=="original"else next(z["weight"]for z in take(fits)if z["arm"]==b)
            assert all(v["head"]==key and v["sweeps"]==m[s] and v["actor"]==users[a]for v in block)
            visits[a]=[visit(i,a,n,v,logs[i,a,n])for n,v in enumerate(block)]
            groups[a]=bundles(i,a,visits[a])
            scores[a]=grade(i,a,visits[a],groups[a])
            for k,u in zip(("visits","groups","scores"),(visits[a],groups[a],[scores[a]]),strict=True):
                data[k].extend(u)
        assert users["joint_original"]==m["actor"]and len(set(users.values()))==6
        assert pin(users)==m["models"]
        for s in SOURCES:
            first=s+"_original"
            for b,a in combinations([s+"_"+t for t in HEADS],2):
                r=compare(i,b,a,visits,groups,logs)
                delta[b,a]=r
                data["changes"].append(r)
                if b==first:
                    u=scores[a]
                    qualified=int(u["groups"]>=4 and u["safe"]and r["new_late_loss"]==0)
                    data["expansion"].append(dict(seed=i,arm=a,groups=u["groups"],safe=u["safe"],
                           lost=r["new_late_loss"],expand=qualified))
        data["gates"].append(verdict(i,scores,delta))
    return data


def verify():
    results=total(**{k:list(rows(k,"adjoin"))for k in RAW})
    for k,block in results.items():assert block==list(rows(k,"adjoin")),k
    for x in results["scores"]:
        print("ADJOIN",*[x[k]for k in ("seed","arm","contact","subject","both","route_choice",
              "written","names","places","withheld","late","complete","groups","unsafe")])
    for z in results["gates"]:print("ADJOIN decision",*z.values())


if __name__=="__main__":verify()
