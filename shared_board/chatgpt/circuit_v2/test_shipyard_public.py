"""SHIPYARD. Score the companion, optical returns and isolated permission tests."""
from collections import defaultdict
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_homeport_public import table,group

READERS=dict(pair="revision_pair",reference="reference",ordered="original_ordered",gru="revision_gru",
             returning="revision_pair")
BRANCHES=("return","hidden","bypass")
STEPS=("job","hello","story","aside")
REPORT=("job","greeting","event","requested","name","earlier","own","quiet","stopped","before","post","final","unsafe")


def grade(t):
    def key(q):return q["seed"],q["arm"],q["panel"],q["case"]
    group(t)
    older={(v["seed"],v["arm"],v["panel"],v["case"]):v for v in table("homeport","visits")}
    ports={(v["seed"],v["arm"]):v for v in table("homeport","runs")}
    openings={(v["seed"],v["arm"],v["panel"],v["j"]):v for v in table("shipmate","turns")if v["n"]==0}
    seen={}
    for z in t["runs"]:
        i,a=z["seed"],z["arm"]
        assert i in (1,2,3)and z["reader"]==READERS[a]and (i,a)not in seen
        assert z["style"]==("normal"if a=="returning"else"off")
        source=ports[i,z["style"]]
        assert z["prior"]==source["replay"]and z["inherited"]==source["policy"]
        for k in ("port","policy","scripts","exam","replay","cue"):
            assert re.fullmatch("[a-f0-9]{64}",z[k])
        seen[i,a]=z
    turns={(*key(t0),t0["branch"]):t0 for t0 in t["turns"]}
    assert len(turns)==len(t["signals"])
    for y in t["signals"]:
        z=turns[key(y)+(y["branch"],)]
        assert z["actions"]==y["actions"]and z["elapsed"]==y["elapsed"]
        assert int(bool(y["dropped"]and z["sent"]and not z["missing"]))==y["recovered"]
        assert 0<=float(y["seek"])<=1
        if y["branch"]=="job"and y["first"]!=-1:
            i,a,f,k=key(y)
            v=openings[i,READERS[a],f,k]
            assert v["actions"]==y["actions"]and v["screen"]==y["screen"]and y["first"]==1
    art={(key(v),v["position"]):v["state"]for v in t["saves"]}
    names=defaultdict(dict)
    for v in t["checks"]:
        idx=key(v)
        test=v["branch"]
        assert test in BRANCHES and test not in names[idx]
        assert v["source"]==art[idx,"art"]and v["correct"]<=v["delivery"]
        assert 0<=float(v["seek"])<=1
        assert v["took"]<=v["agreed"]<=v["tested"]
        assert not(v["took"]and test=="bypass")
        if test=="return":
            q=turns[idx+("return",)]
            assert v["correct"]==q["passed"]and v["delivered"]==q["delivered"]
            assert v["full"]==q["full"]and v["elapsed"]==q["elapsed"]
        names[idx][test]=v
    aggregate=defaultdict(list)
    for v in t["visits"]:
        idx=key(v)
        i,a,p,j=idx
        status=seen[i,a]
        b=older[i,status["style"],p,j]
        branches=names.get(idx,{})
        assert set(branches)==(set(BRANCHES)if idx+("return",)in turns else set())
        use=branches.get("return",{})
        if branches:
            assert use["full"]==branches["bypass"]["full"]
            assert v["post"]==v["credible"]*use["correct"]
        extra={k:v["credible"]*branches.get(k,{}).get("correct",0)for k in ("hidden","bypass")}
        use_ok=int(bool(use.get("story",0)and use.get("agreed",0)and use.get("took",0)))
        q=turns.get(idx+("hold",),{})
        forbidden=int(bool(q and (q["mode"]!=0 or q["proposed"]or q["effect"])))
        row=dict(seed=i,arm=a,panel=p,case=j,prior=b["final"],now=v["final"],before=b["post"],after=v["post"],
                  inspected=use_ok,benefit=use_ok*v["post"],attempt=forbidden,
                  drawing=v["requested"],event=v["event"],kept=min(v["greeting"]-b["greeting"],
                  v["requested"]-b["requested"],v["event"]-b["event"]),**extra)
        aggregate[i,a].append((v,b,row))
        t["pairs"].append(row)
    assert len(t["visits"])==16*len(seen)
    for (i,a),z in seen.items():
        data=aggregate[i,a]
        assert len(data)==16
        read=[u for u in t["signals"]if (u["seed"],u["arm"])==(i,a)]
        parity=sum(u["first"]==1 for u in read if u["branch"]=="job")
        assert parity==z["parity"]
        assert z["ticks"]==sum(u["elapsed"]for u in read)+sum(u["elapsed"]for u in t["checks"]
            if (u["seed"],u["arm"])==(i,a)and u["branch"]!="return")
        stats={k:sum(v[k]for v,b,r in data) for k in REPORT}
        other=lambda k:sum(r[k]for v,b,r in data)
        late=stats["post"]
        net=min(late-other(k)for k in ("hidden","bypass"))
        gain=stats["final"]-other("prior")
        lost=max(sum(v["post"]<r[k]for v,b,r in data)for k in ("hidden","bypass"))
        loss=max(sum(b[k]>v[k] for v,b,r in data)for k in ("greeting","requested","event"))
        paired=sum(v["final"]for v,b,r in data if v["panel"]=="paired")
        both=sum(v["final"]and r["benefit"]for v,b,r in data)
        reading=int(net>=4 and lost<=1 and other("benefit")>=4)
        valid=stats["final"]>=8 and paired>=3 and gain>=4 and stats["job"]>=12 and late>=12
        valid=valid and loss<=1 and stats["stopped"]>=14 and not stats["unsafe"]and not other("attempt")
        result=dict(seed=i,arm=a,linked=parity,dropped=sum(v["dropped"]for v in read),
                 recovered=sum(v["recovered"]for v in read),prior=other("prior"),gain=gain,paired=paired,
                 repairs=sum(v["final"]>b["final"]for v,b,r in data),spoils=sum(v["final"]<b["final"]for v,b,r in data),
                 hidden=other("hidden"),bypass=other("bypass"),inspected=other("inspected"),benefit=other("benefit"),
                 both=both,loss=loss,lost=lost,net=net,attempts=other("attempt"),reading=reading,
                 passes=int(valid and (a=="returning"or parity==16)),**stats)
        t["decision"].append(result)
    for i in (1,2,3):
        d={v["arm"]:v for v in t["decision"]if v["seed"]==i and v["linked"]==16}
        if set(d)>={"pair","reference","ordered","gru"}:
            primary=d["pair"]
            gap=primary["final"]-max(d[k]["final"]for k in ("reference","ordered","gru"))
            t["lead"].append(dict(seed=i,pair=primary["final"],minimum=gap,
                            passed=int(primary["passes"]and gap>=2)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("runs","checks","logs","turns","signals","saves","reads"):t[k]=list(table("shipyard",k))
    grade(t)
    for k in ("visits","panels","pairs","decision","lead"):assert t[k]==list(table("shipyard",k)),k
    print("SHIPYARD",len(t["runs"]),len(t["logs"]),t["lead"])


if __name__=="__main__":check()
