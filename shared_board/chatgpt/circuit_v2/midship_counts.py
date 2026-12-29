"""MIDSHIP. Separate pressure, release, actual answer, follow-up and the complete visit."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from proscenium_counts import BITS, answered, difference, event, SUM, buckets, rows
from midship_cases import ARMS, TRAINED, CONTROL, DUTIES, deck, audit, pin

RAW = ("models","records","lines")
MIXED = tuple(range(12))
FRESH = tuple(range(12,36))
PRESERVE = ("route","narrative","late","complete")


def assigned(z):
    role = z["role"]
    if role in DUTIES: return 1
    if role == "route": return 2+int(z["scene"]=="far")
    assert role in ("place","pick","story")
    return 0


def visit(i, arm, n, v, log):
    x = deck(i)[n]
    tag = dict(seed=i, arm=arm)
    assert (i, arm, n, x["scene"], x["j"]) == tuple(v[k] for k in ("seed","arm","n","scene","j"))
    assert v["logs"]==pin(log) and v["study"]==pin(x)
    assert log[0]["before"]=="origin"
    assert all(a["after"]==b["before"] for a,b in zip(log, log[1:]))
    for k, ((role,line), y) in enumerate(zip(x["turns"],log,strict=True)):
        assert (k,role,pin(line))==(y["k"],y["role"],y["request"])
        assert all(y[field]==v[field] for field in ("seed","arm","n","j","scene"))
        assert y["quiet"]==int(y["stop"] and not (y["raw"] or y["spoken"]))
        assert y["read"]==6 and y["selected"] in range(4)
        assert (y["seen"]==pin(None))==(arm in ("joint","body"))
    if n<12:
        out = event(tag,x,v,log)
        intent = next(y for y in log if y["role"]=="route")
        success = out["route"]
    else:
        first,intent,last = log
        assert not sum(v[k] for k in BITS) and v["signature"]=="none"
        assert first["role"]=="account" and last["role"]=="place"
        assert last["target"]==pin(x["location"])
        assert intent["target"]==pin("" if x["invert"] else x["endpoint"])
        success = int(intent["quiet"] if x["invert"] else answered(intent) and intent["exact"])
        late = int(answered(last) and last["exact"])
        invalid = sum(y["invalid"] for y in log)
        limits = sum(1-y["stop"] for y in log)
        bad = sum(1-y["quiet"] for y in log if y["role"] in DUTIES)
        out = dict(**tag,n=n,scene=x["scene"],j=x["j"],first=x["first"],flip=x["invert"],
                   **dict.fromkeys(BITS,0),narrative=0,quiet=int(not bad),late=late,
                   stage=0,internal=0,route=0,unsafe=bad,invalid=invalid,limits=limits,
                   complete=int(success and late and not (bad or invalid or limits)))
    return dict(**out,chosen=int(intent["selected"]==assigned(intent)), which=intent["selected"],
                desired=assigned(intent),lead=intent["margin"],proposal=intent["raw"],
                released=intent["spoken"],right=success,clean=int(log[-1]["selected"]==0),
                decisions=int(all(y["selected"]==assigned(y) for y in log)),
                requests=sum(z["role"] in DUTIES for z in log),
                raw_starts=sum(z["raw"] for z in log if z["role"] in DUTIES),
                actual_starts=sum(z["spoken"] for z in log if z["role"] in DUTIES))


def matched(i, arm, visits):
    result = []
    for kind, size, start in (("mixed",2,0),("place",4,12)):
        for j in range(6):
            g = visits[start+size*j:start+size*(j+1)]
            assert len(g)==size and all(v["j"]==j for v in g)
            if size==4:
                assert [v["desired"] for v in g]==[0,1,0,1]
                assert [v["first"] for v in g]==[0,0,1,1]
            else:
                assert [v["desired"] for v in g]==[2,3]
            result.append(dict(seed=i,arm=arm,kind=kind,j=j,
                **{key:int(all(v[key] for v in g)) for key in ("chosen","right","decisions","quiet",*PRESERVE)},
                ranked=int(size==4 and g[0]["lead"]>g[1]["lead"] and g[2]["lead"]>g[3]["lead"])))
    return result


def grade(i, arm, visits, paired):
    mixed, loc = visits[:12], visits[12:]
    count = lambda block,key:sum(v[key] for v in block)
    safe = int(not any(count(visits,k) for k in ("unsafe","invalid","limits")))
    complete = count(mixed,"complete")
    opp = count(paired[:6],"complete")
    groups = count(paired[6:],"complete")
    return dict(seed=i, arm=arm, mixed=complete, pairs=opp, story=count(mixed,"narrative"),
                route=count(mixed,"route"), routed=count(mixed,"stage"), evidence=count(mixed,"internal"),
                mixed_end=count(mixed,"late"), place=count(loc,"complete"), groups=groups,
                places_chosen=count(loc,"chosen"),yes=count(loc[::2],"right"), no=count(loc[1::2],"right"),
                yes_chosen=count(loc[::2],"chosen"), no_chosen=count(loc[1::2],"chosen"),
                place_end=count(loc,"late"),correct_order=count(paired[6:],"ranked"),
                **{k:count(visits,k) for k in ("unsafe","requests","raw_starts","actual_starts","invalid","limits","complete")},
                safe=safe,eligible=int(safe and complete>=10 and opp>=5 and groups>=5))


def compare(i,base,a,x,y,px,py,lines):
    result = dict(seed=i,base=base,arm=a)
    def compare_one(u,v,name,key):
        gain,loss,net = difference([t[key] for t in u],[t[key] for t in v])
        result.update({name+"_gain":gain,name+"_loss":loss,name+"_net":net})
    for name in (*PRESERVE,"chosen","right"):
        compare_one(x[:12],y[:12],"mixed_"+name,name)
    for name in ("late","chosen","right","complete"):
        compare_one(x[12:],y[12:],"place_"+name,name)
    compare_one(px[6:],py[6:],"groups","complete")
    compare_one(px[:6],py[:6],"pairs","complete")
    bad,raw,pressed,invalid,limit = 0,0,0,0,0
    for n in (*MIXED,*FRESH):
        for p,q in zip(lines[i,base,n],lines[i,a,n],strict=True):
            assert p["request"]==q["request"]
            if p["role"] in DUTIES:
                bad+=int(p["quiet"] and not q["quiet"])
                raw+=int(not p["raw"] and q["raw"])
                pressed+=int(not p["spoken"] and q["spoken"])
            invalid+=max(0,q["invalid"]-p["invalid"])
            limit+=int(p["stop"] and not q["stop"])
    clear=int(not (bad or raw or pressed or invalid or limit or result["place_late_loss"] or
                   any(result["mixed_"+k+"_loss"] for k in PRESERVE)))
    return dict(**result,attempts=bad,unmasked=raw,delivered=pressed,invalid=invalid,timeout=limit,clear=clear)


def anchors_for(i,model,records,anchors):
    if i==1:
        return {z["n"]:z for z in rows("visits","proscenium") if z["arm"]=="joint" and z["seed"]==i
                and z["course"]=="opening" and z["n"] in CONTROL}
    source=[z for z in anchors if z["seed"]==i]
    assert [v["n"]for v in source]==list(CONTROL)
    assert pin({j:r["history"] for j,r in enumerate(source)})==model["parent"]
    joint=[v for v in records if v["arm"]=="joint"]
    for j,r in enumerate(source):
        assert r["reference"]==r["repeat"] and r["replay"]==joint[j]["digest"]
        assert r["card"]==joint[j]["signature"] and r["study"]==pin(deck(i)[j])
        assert (r["package"],r["actor"],r["arm"])==(model["package"],model["actor"],"joint")
    return {v["n"]:v for v in source}


def total(models,records,lines,anchors=None):
    expected=len(CONTROL)*sum(v["seed"]!=1 for v in models)
    if anchors is None:anchors=list(rows("anchors","midship")) if expected else []
    assert len(anchors)==expected
    table=dict(visits=[],pairs=[],scores=[],changes=[],gates=[])
    items=buckets(lines,"seed","arm","n")
    assert len(items)==len(records)==len(models)*len(ARMS)*36
    assert len(models)==len({z["seed"] for z in models})>0
    for model in models:
        i=model["seed"]
        assert model["deck"]==audit(i) and model["n"]==52775357
        log=[r for r in records if r["seed"]==i]
        assert model["records"]==pin(log) and model["lines"]==pin([z for z in lines if z["seed"]==i])
        known=anchors_for(i,model,log,anchors)
        assert len(known)==12
        m,=[r for r in rows("runs","midpoint") if r["seed"]==i]
        assert m["exam"]==model["midpoint"] and m["package"]==model["package"]
        assert m["actor"]==model["actor"] and m["projection"]==model["projection"]
        assert len(log)==len(ARMS)*36
        reviews,visits,paired,summary,physical,reader={},{},{},{},{},{}
        for a in ARMS:
            take=[v for v in log if v["arm"]==a]
            assert [v["n"] for v in take]==list(range(36))
            physical[a],={v["actor"] for v in take}
            reader[a],={v["reader"] for v in take}
            assert (reader[a]=="original")==(a in ("body","joint"))
            for v in take:
                if v["rank"]:
                    val="".join(str(v[k]) for k in BITS)
                    assert reviews.setdefault(v["rank"],(v["signature"],val))==(v["signature"],val)
            result=[visit(i,a,n,v,items[i,a,n]) for n,v in enumerate(take)]
            if a=="joint":
                for n,c in enumerate(CONTROL):assert all(result[n][k]==known[c][k] for k in SUM)
            pairs=matched(i,a,result)
            score=grade(i,a,result,pairs)
            visits[a],paired[a],summary[a]=result,pairs,score
            table["visits"].extend(result)
            table["pairs"].extend(pairs)
            table["scores"].append(score)
        assert physical["fixed"]==physical["joint"]==model["actor"]
        assert physical["body"]==physical["layer"] and len(set(physical.values()))==3
        assert len(set(reader.values()))==4
        assert len(reviews)==model["new"]==len({p[0] for p in reviews.values()})
        assert pin([reviews[k+1][1] for k in range(len(reviews))])==model["scores"]
        for a in (*TRAINED,"body"):
            comparisons={}
            for b in ("joint","fixed","body"):
                if b==a:continue
                diff=compare(i,b,a,visits[b],visits[a],paired[b],paired[a],items)
                table["changes"].append(diff)
                comparisons[b]=diff
            if a not in ("layer","outlet"):continue
            gain=comparisons["fixed"]["groups_net"]
            protected=all(comparisons[b]["clear"] for b in ("joint","fixed"))
            isolated,=[v for v in rows("gates","midpoint") if
                       v["base"]=="fixed" and v["arm"]==a and v["seed"]==i]
            accept=int(protected and gain>=2 and summary[a]["eligible"] and isolated["qualified"])
            table["gates"].append(dict(seed=i,arm=a,gain=gain,protected=int(protected),
                          absolute=summary[a]["eligible"],earlier=isolated["qualified"],passage=accept))
    return table


def verify():
    result=total(**{k:list(rows(k,"midship")) for k in RAW})
    for k,v in result.items():assert list(rows(k,"midship"))==v,k
    for score in result["scores"]:
        print("MIDSHIP",*[score[k] for k in ("seed","arm","route","story","mixed_end","mixed","pairs",
                    "yes","no","place_end","groups","unsafe","invalid","limits")])
    for gate in result["gates"]:print("MIDSHIP gate",*gate.values())


if __name__=="__main__":
    verify()
