"""SPAREKEYR. Recount conflict-controlled writes, selected triple and protection checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_counts import rows,buckets,changed,pin
from switchplate_cases import deck,TRIALS
from tailgate_cases import cases,KINDS

ARMS=("control","mean_joint","mean_apart","last_joint","last_apart")
BITS=("opening","demo","opened","kept","tool","holder","place","live","opposite","later",
      "unexpected","whole","raw","donor","swap")


def quartets(data):
    return [dict(whole=int(all(q["whole"]for q in data[j:j+4])))for j in range(0,len(data),4)]


def stats(runs,items,earlier,challenge,curve):
    assert runs
    registered=list(deck())
    guide=buckets((v for v in rows("items","switchplate")if v["course"]=="guide"and v["arm"]=="both"),"seed","panel","deck")
    fixed=buckets((v for v in rows("items","sparekey")if v["shape"]=="conflict"),"seed")
    practice=buckets((v for v in rows("runs","switchplate")if v["course"]=="guide"),"seed")
    trials=buckets(items,"seed","arm","panel","deck")
    allitems,old,tests,logs=[buckets(v,"seed","arm")for v in (items,earlier,challenge,curve)]
    assert len(allitems)==len(old)==len(tests)==len(runs)
    result=[];extra=[];gates=[];changes=[]
    for (i,),arms in buckets(runs,"seed").items():
        assert tuple(r["arm"]for r in arms)==ARMS
        base,=practice[i,]
        for r in arms:
            a=r["arm"]
            row=dict(seed=i,arm=a)
            assert r["start"]==base["endpoint"]and r["origin"]==base["checkpoint"]
            tag=i,a
            for name,values,n in (("items",allitems,864),("earlier",old,264),("challenge",tests,192)):
                assert len(values[tag])==n and pin(values[tag])==r[name],name
            if a=="control":
                assert tag not in logs and r["model"]==r["start"]
            else:
                assert r["steps"]==640 and r["replay"]==10 and r["adjust"]==195
                assert len(logs[tag])==8 and pin(logs[tag])==r["curve"]and logs[tag][-1]["model"]==r["model"]
            prior=sum(int(v["use"]or v["hold"])for v in old[tag])
            assert tuple(p for p, in buckets(allitems[tag],"panel"))==TRIALS
            for (p,),data in buckets(allitems[tag],"panel").items():
                for k,(v,z)in enumerate(zip(data,registered,strict=True)):
                    assert (v["group"],v["flip"],v["goal"])==(z[0],z[2],z[3])
                    assert v["cast"]==pin(z[5])and v["request"]==pin(z[-1][p])
                    assert v["deck"]==("seen"if k<48 else "fresh")
                    assert all(v[t]in (0,1)for t in BITS)
                    assert v["live"]==v["tool"]*v["holder"]*v["place"]
                    main=1-v["opened"]if p=="quiet"else v["live"]
                    assert v["whole"]==main*v["later"]*(1-v["opening"])*(1-v["demo"])*(1-v["unexpected"])
                    if p=="split"and a=="control":
                        t=fixed[i,][k]
                        assert t["j"]==k and v["raw"]==t["triple"]
                        assert all(t[t0]==v[t0]for t0 in ("opened","live","later","donor"))
            for v,(p,j,x,y)in zip(tests[tag],cases(),strict=True):
                assert (v["panel"],v["j"],v["x"],v["y"])==(p,j,pin(x),pin(y))
                assert v["opened"]*v["rejected"]==v["paired"]
            transfer=1
            for p in KINDS:
                data=[v for v in tests[tag]if v["panel"]==p]
                assert len(data)==48
                z={k:sum(v[k]for v in data)for k in ("opened","rejected","paired","hold_yes","hold_no")}
                transfer&=int(z["paired"]>=40 and z["rejected"]==48)
                extra.append(dict(**row,panel=p,**z))
            drops=[]
            quiet=demo=unexpected=0
            for p in TRIALS:
                for d in ("seen","fresh"):
                    sel=dict(**row,deck=d,panel=p)
                    group=trials[i,a,p,d]
                    assert len(group)==48
                    nums={k:sum(v[k]for v in group)for k in BITS}
                    groups=sum(v["whole"]for v in quartets(group))
                    moved=sum(v["raw"]*v["donor"]for v in group)
                    influenced=sum(v["live"]*v["swap"]for v in group)
                    result.append(dict(**sel,**nums,groups=groups,follow_raw=moved,follow_live=influenced))
                    demo+=nums["demo"]
                    quiet+=nums["opened"]if p=="quiet"else 0
                    unexpected+=nums["opening"]+nums["unexpected"]
                    source=guide[i,p,d]
                    for k0 in (("later","live")if p in ("ask","act")else ("later",)):
                        q=changed([dict(live=v["correct"],later=v["later"])for v in source],group,k0)
                        changes.append(dict(**sel,base="guide",field=k0,**q))
                        drops.append(q["spoils"])
                    if p=="split":
                        paired=a.replace("_apart","_joint")
                        for original in dict.fromkeys(("control",paired)):
                            ref=trials[i,original,p,d]
                            for key in ("live","whole","groups"):
                                q=changed(quartets(ref),quartets(group),"whole")if key=="groups"else changed(ref,group,key)
                                changes.append(dict(**sel,base=original,field=key,**q))
                        if d=="fresh":
                            split=dict(groups=groups,delta=groups-q["before"],raw=nums["raw"],live=nums["live"],
                                   observed=moved,donor=influenced,late=nums["later"])
            raw=split["raw"];live=split["live"]
            core=int(raw>=40 and live>=40 and split["groups"]>=8 and split["observed"]*4>=3*raw
                     and split["donor"]*4>=3*live and not (quiet or demo or unexpected or prior)and max(drops)<=2)
            effect=int(core and a.endswith("_apart")and split["delta"]>=4)
            gates.append(dict(**row,**split,demo=demo,quiet=quiet,unexpected=unexpected,prior=prior,
                         worst=max(drops),core=core,effect=effect,transfer=transfer,passed=effect*transfer))
    return dict(summary=result,extended=extra,changes=changes,gate=gates)


FIELDS=("runs","items","earlier","challenge","curve")


def verify():
    table=stats(*(list(rows(k,"sparekeyr"))for k in FIELDS))
    for k,vs in table.items():assert list(rows(k,"sparekeyr"))==vs,k
    for r in table["gate"]:
        if r["arm"]=="last_apart":print("SPAREKEYR",r)


if __name__=="__main__":verify()
