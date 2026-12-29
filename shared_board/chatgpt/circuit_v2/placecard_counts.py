"""PLACECARD. Recount released words, actual silence and complete crossovers without a model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midship_counts as prior
from midship_counts import BITS, answered, difference, buckets, rows, DUTIES
from placecard_cases import deck, audit, schedule, pattern, pin, ARMS, TRAIN, ALL, OLD, FRESH, STEPS

RAW=("models","fits","steps","records","lines")


def course(model,fits,steps):
    i=model["seed"]
    assert (model["n"],model["order"],model["deck"])==(28541,pin(schedule(i)),audit(i))
    assert [f["arm"]for f in fits]==list(TRAIN)
    assert len({f["reader"]for f in fits})==len({f["actual"]for f in fits})==len(TRAIN)
    assert len({f["inputs"]for f in fits})==1
    audit_trails=set()
    stats=[]
    for fit in fits:
        a=fit["arm"]
        group=[r for r in steps if r["arm"]==a]
        assert len(group)==STEPS and pin(group)==fit["log"]
        assert [x["step"]for x in group]==list(range(1,STEPS+1))
        assert [x["batch"]for x in group]==[t[0]for t in schedule(i)]
        assert (fit["n"],fit["rate"],fit["clip"],fit["ten"])==(32*STEPS,1000,1,10)
        assert fit["parent"]==model["projection"]!=fit["reader"]==group[-1]["weight"]
        assert all(len(t["opt"])==len(t["weight"])==64 for t in group[99:110])
        assert [x["half"]for x in group]==[t[1]for t in schedule(i)]
        audit_trails.add(pin([(x["words"],x["work"])for x in group]))
        for s in range(0,len(group),256):
            b=group[s:s+256]
            assert len(b)==256
            stats.append(dict(seed=i,arm=a,step=s+256,
                **{k:sum(z[k]for z in b)for k in ("rehearsal","authority","primary","reference","words","work","address_count")},
                possible=16*256,sites=6*256,peak=max(z["norm"]for z in b),final=b[-1]["norm"]))
    assert len(audit_trails)==1
    return stats


def visit(i,a,n,v,lines):
    x=deck(i)[n]
    assert (v["seed"],v["arm"],v["n"],v["j"],v["scene"])==(i,a,n,x["j"],x["scene"])
    assert v["logs"]==pin(lines) and v["study"]==pin(x)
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
    if n in OLD:return prior.visit(i,a,n,v,lines)
    origin,ask,after=lines
    assert [z["role"]for z in lines]==["account","quiet"if x["invert"]else "pick","place"]
    assert not sum(v[z]for z in BITS) and v["signature"]=="none"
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
    assert len(visits)==96
    result=[]
    for j in range(12):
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


def grade(i,a,visits,groups,earlier):
    add=lambda key,data:sum(t[key]for t in data)
    active=visits[::2]
    quiet=visits[1::2]
    person=[r for r in active if r["scene"]=="person"]
    place=[r for r in active if r["scene"]=="place"]
    assert len(active)==len(quiet)==48 and len(person)==len(place)==24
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
    meet=safe and result["groups"]>=10 and min(result["names"],result["places"])>=22 and result["late"]>=94
    return dict(**result,ready=int(meet),earlier=earlier["eligible"],absolute=int(meet and earlier["eligible"]))

def compare(i,b,a,visits,group,logs):
    out=dict(seed=i,base=b,arm=a)
    def score(name,x,y,k):
        gain,loss,net=difference([z[k]for z in x],[z[k]for z in y])
        out.update({name+"_gain":gain,name+"_loss":loss,name+"_net":net})
    x,y=visits[b],visits[a]
    assert [v["n"]for v in x]==[v["n"]for v in y]==list(ALL)
    score("active",x[36::2],y[36::2],"right")
    score("withdraw",x[37::2],y[37::2],"right")
    score("groups",group[b],group[a],"complete")
    for k in ("route","narrative"):score(k,x[:12],y[:12],k)
    for k in ("complete","late"):
        score("old_"+k,x[:36],y[:36],k)
        score("new_"+k,x[36:],y[36:],k)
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
    keys=("route_loss","narrative_loss","old_late_loss","old_complete_loss","new_late_loss")
    clear=int(not any(hazards.values()) and not any(out[k] for k in keys))
    return dict(**out,**hazards,clear=clear)


def verdict(i,a,relative,joint,totals):
    assert a in ("form","locate") and joint["base"]=="joint"
    assert relative["arm"]==a==joint["arm"]
    base="form" if a=="locate" else "permission"
    assert relative["base"]==base
    net=relative["groups_net"]
    active=relative["active_net"]
    protected=relative["clear"] and joint["clear"]
    return dict(seed=i,arm=a,base=base,groups=net,active=active,safe=protected,
        absolute=totals["absolute"],passed=int(protected and totals["absolute"] and active>=4 and net>=2))


def total(models,fits,steps,records,lines):
    table={key:[] for key in ("training","original","baseline","earlier","visits","groups","scores","changes","gates")}
    logs=buckets(lines,"seed","arm","n")
    actual={q["seed"]for q in models}
    assert len(models)==len(actual)>0 and actual<={1,2,3}
    assert len(logs)==len(records)==len(models)*len(ARMS)*len(ALL)
    assert len(steps)==len(fits)*STEPS==len(models)*len(TRAIN)*STEPS
    back={r["seed"]:r for r in rows("models","midship")}
    reference={(r["seed"],r["n"]):r for r in rows("visits","midship") if r["arm"]=="joint"}
    old_lines=buckets([q for q in rows("lines","midship") if q["arm"]=="joint"],"seed","n")
    for m in models:
        i=m["seed"]
        take=lambda block:[r for r in block if r["seed"]==i]
        base=back[i]
        assert (base["n"],base["package"],base["actor"])==(52775357,m["package"],m["actor"])
        train=take(fits)
        table["training"].extend(course(m,train,take(steps)))
        assert pin(take(records))==m["records"] and pin(take(lines))==m["lines"]
        users={"joint":(m["actor"],m["projection"])}
        users.update({t["arm"]:(t["actual"],t["reader"]) for t in train})
        assert len(set(users.values()))==4
        review,visits,group,totals={},{},{},{}
        for a in ARMS:
            result=[]
            block=[r for r in take(records)if r["arm"]==a]
            assert [r["n"]for r in block]==list(ALL)
            for n,r in enumerate(block):
                assert (r["actor"],r["reader"])==users[a]
                if r["rank"]:
                    bits="".join(str(r[k])for k in BITS)
                    assert review.setdefault(r["rank"],(r["signature"],bits))==(r["signature"],bits)
                z=visit(i,a,n,r,logs[i,a,n])
                if n in OLD and a=="joint":
                    assert reference[i,n]==z
                    ref=old_lines[i,n]
                    assert all(all(p[k]==q[k]for k in p) for p,q in zip(ref,logs[i,a,n],strict=True))
                result.append(z)
            paired=prior.matched(i,a,result[:36])
            old_score=prior.grade(i,a,result[:36],paired)
            table["original"].extend(result[:36])
            table["baseline"].extend(paired)
            table["earlier"].append(old_score)
            groups=bundles(i,a,result[36:])
            score=grade(i,a,result[36:],groups,old_score)
            table["visits"].extend(result[36:])
            table["groups"].extend(groups)
            table["scores"].append(score)
            visits[a],group[a],totals[a]=result,groups,score
        assert len(review)==m["new"]==len({q[0]for q in review.values()})
        assert pin([review[n+1][1]for n in range(len(review))])==m["scores"]
        for b,a in zip(ARMS,TRAIN):
            joint=compare(i,"joint",a,visits,group,logs)
            table["changes"].append(joint)
            if b!="joint":
                contrast=compare(i,b,a,visits,group,logs)
                table["changes"].append(contrast)
                table["gates"].append(verdict(i,a,contrast,joint,totals[a]))
    return table


def verify():
    data=total(**{k:list(rows(k,"placecard"))for k in RAW})
    for name,block in data.items():assert list(rows(name,"placecard"))==block,name
    for z in data["scores"]:
        print("PLACECARD",*[z[k]for k in ("seed","arm","contact","subject","both","route_choice",
              "written","names","places","withheld","late","complete","groups","unsafe")])
    for z in data["gates"]:print("PLACECARD decision",*z.values())


if __name__=="__main__":verify()
