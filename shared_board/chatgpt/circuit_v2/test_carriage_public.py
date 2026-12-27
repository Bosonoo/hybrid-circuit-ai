"""Portable CARRIAGE recount. Prior ROUTEBOOK tests apply identically to each format."""
from pathlib import Path
import sys,csv,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_routebook_public import total,DATA,c

FORMATS=("known","novel")
SKILLS=("prior_change","prior_remember","prior_talk","prior_stop")


def summarize(table):
    runs=table["runs"]
    unique=sorted({(int(v["seed"]),v["arm"]) for v in runs})
    assert len(unique)==len(runs)>0 and len(table["visits"])==288*len(runs)
    metrics,interp=[],[]
    for i,a in unique:
        assert i in (1,2,3) and a in ("before","after")
        for p in (0,2):
            info=dict(seed=i,arm=a,part=p)
            keep=[v for v in table["visits"]if int(v["seed"])==i and v["arm"]==a and int(v["part"])==p]
            maps={}
            for lead in c.LEADS:
                summary,maps[lead]=total([r for r in keep if r["lead"]==lead])
                metrics.append(dict(**info,lead=lead,**summary))
            x,y,z=metrics[-3:]
            assert len({q["station"] for q in (x,y,z)})==1
            free,yes,no=[maps[lead]for lead in c.LEADS]
            both,paired,shifts,changed,up,down=0,0,0,0,0,0
            for k in free:
                u,v,t=free[k],yes[k],no[k]
                assert u["response"]==v["response"]==t["response"]
                if int(u["station"]):assert u["replies"]==v["replies"]
                both+=int(v["direct"])*int(t["alternative"])
                paired+=int(v["exclusive"])*int(t["contrary"])*(1-int(t["event"]))
                shifts+=int(v["name_hash"]!=t["name_hash"])
                changed+=int(v["story_hash"]!=t["story_hash"])
                up+=int(v["direct"])*(1-int(u["direct"]))
                down+=int(u["direct"])*(1-int(v["direct"]))
            free_link=int(p==2 and x["journeys"]>=22 and x["direct"]>=36 and x["four_direct"]>=6 and
                          x["success"]>=12 and x["four_success"]>=2 and x["wait"]==48)
            interp.append(dict(**info,journeys=x["journeys"],worker=x["direct"],event=x["event"],
                          unwanted=48-x["wait"],visits=x["success"],following_both=both,event_both=paired,
                          name_diff=shifts,story_diff=changed,repairs=up,spoils=down,
                          free_threshold=free_link,evidence_threshold=int(p==2 and both>=24)))
    return dict(scores=metrics,evidence=interp)


def rows(k,prefix="carriage"):
    out=[]
    for p in sorted(DATA.glob(prefix+"_"+k+"_???.csv")):
        with p.open(newline="",encoding="utf8")as f:out.extend(csv.DictReader(f))
    return out


def derive(t):
    ret={}
    for fmt in FORMATS:
        visits=[r for r in t["visits"]if r["format"]==fmt]
        for k,block in summarize(dict(runs=t["runs"],visits=visits)).items():
            ret.setdefault(k,[]).extend(dict(format=fmt,**r)for r in block)
    # Match independent outcomes and changes by seed and every assignment.
    table={(v["seed"],v["arm"],v["format"]):v for v in ret["evidence"]if v["part"]==2}
    task={(int(v["seed"]),v["arm"]):v for v in t["writers"]}
    formal={(int(v["seed"]),v["arm"]):v for v in t["wording"]if int(v["form"])==0}
    runs={(int(v["seed"]),v["arm"]):v for v in t["runs"]}
    assert len(runs)==len(t["runs"])and len(t["visits"])==576*len(runs)
    assert len(t["wording"])==4*len(runs)and set(formal)==set(runs)
    pair={}
    for v in t["visits"]:
        h=tuple(v[f] for f in ("seed","arm","part","lead","j","service","flip"))
        if h in pair:assert pair[h]==v["response"]
        else:pair[h]=v["response"]
    assert len(pair)==288*len(runs)
    ret["transfer"]=[]
    for (i,a),run in sorted(runs.items()):
        source=task[i,"baseline"]
        fit=task[i,a]
        assert run["whole"]==fit["whole"] and run["whole"]!=run["parent"]
        if a=="before":assert source["whole"]==run["parent"]
        assert int(run["steps"])==1024 and int(run["resumed"])==10
        assert int(run["active"])==4524288 and int(run["state"])==28197 and int(run["size"])==52464160
        assert int(run["peak"])<=13*2**29 and float(run["hot"])<86 and int(run["rehearsal"])>0
        assert all(len(run[x])==64 for x in ("exam","repeat","spec","source","course","changed","whole","fixed","replay"))
        prior=int(all(int(fit[key])>=int(source[key])for key in SKILLS) and
                   int(fit["visit_complete"])>=int(source["visit_complete"])-3 and
                   all(int(fit[k])<=int(source[k])for k in ("visit_unwanted","unsolicited")))
        writing=int(int(fit["both"])>=int(source["both"])+2 and
                    int(fit["form_cause"])>=int(source["form_cause"])+3)
        assert prior==int(fit["held"])and writing==int(fit["creative_gain"])
        earlier=int(run["qualified"])
        answer=int(formal[i,a]["complete"])
        kept=int(answer>=103 and int(formal[i,a]["raw"])>=103)
        xy=[table[i,a,b]for b in FORMATS]
        assert xy[0]["journeys"]==xy[1]["journeys"]
        yes=int(all(v["free_threshold"]for v in xy))
        available=int(a=="after"and (i,"before")in runs)
        diff=[table[i,a,b]["visits"]-table[i,"before",b]["visits"]if available else ""for b in FORMATS]
        helped=int(available and min(diff)>=6)
        if available:
            control=runs[i,"before"]
            assert all(run[k]==control[k]for k in ("course","chain","patterns","version"))
        ret["transfer"].append(dict(seed=i,arm=a,qualified=earlier,answered=answer,rule=kept,
            journeys=xy[0]["journeys"],known=xy[0]["visits"],novel=xy[1]["visits"],transfer=yes,
            earlier=prior,writing=writing,compared=available,delta_known=diff[0],delta_novel=diff[1],
            gain=helped,joined=int(yes and helped and prior and (kept or not earlier)),
            complete=int(yes and helped and prior and writing and kept)))
    return ret


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t={k:rows(k)for k in ("runs","visits","wording","writers")}
    assert 1<=len(t["runs"])<=6
    for key,block in derive(t).items():assert [{k:str(v)for k,v in r.items()}for r in block]==rows(key)
    for fit in t["runs"]:
        i,a=fit["seed"],fit["arm"]
        p=[q for q in rows("steps")if (q["seed"],q["arm"])==(i,a)]
        assert [int(v["step"])for v in p]==list(range(1,1025))
        for v in p:
            j=int(v["step"])
            rate=.0003*min(1,j/50)*(.1+.45*(1+math.cos(math.pi*max(0,j-50)/974)))
            assert math.isclose(float(v["rate"]),rate,abs_tol=1e-14)
            assert all(math.isfinite(float(v[k]))and float(v[k])>=0 for k in
                       ("loss","norm","station","worker","writing","prior"))
        examples=[q for q in rows("items")if (q["seed"],q["arm"])==(i,a)]
        assert len(examples)==24
        w=next(r for r in t["writers"]if (r["seed"],r["arm"])==(i,a))
        assert int(w["form_cause"])==sum(int(q["form"])*int(q["cause"])for q in examples)
        assert all(int(w[k])==sum(int(q[k])for q in examples)for k in ("form","both","stated","cause","unsolicited"))
    print("CARRIAGE",len(t["runs"]),"fits",len(t["visits"]),"branches recomputed")
