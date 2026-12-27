"""Verify RIVERBED same-state choices using anonymised assessor records."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from riverbed_cases import ARMS,READERS,TIMING,FORMS,MODES,pin,deck
from loom_counts import rows,buckets
NAME="riverbed"
ERRORS=("account","pick","holder","aside","withdraw","withhold","intent","site","guard","route","other")
TAGS=("seed","reader","arm","mode")


def first(r):
    for key,reason in zip(("open","picked","held","aside","cancel"),ERRORS[:5],strict=True):
        if not r[key]:return reason
    if r["right"]:return "pass"
    if r["which"]==2:return "withhold"
    if r["intent"]!=4:return "intent"
    if r["form"]!="literal"and not r["topic"]:return "site"
    if r["veto"]:return "guard"
    return "route"if not r["computed"]else "other"


def assess(table,timing,form):
    samples=sorted(table,key=lambda x:x["j"])
    assert len(samples)==len(deck())
    for j,(r,(n,l,w,_,_,qs,t))in enumerate(zip(samples,deck(),strict=True)):
        assert r["j"]==j and (r["n"],r["side"],r["which"])==(n,l,w)==(j//6,j//3%2,j%3)
        assert r["timing"]==timing and r["form"]==form and r["asked"]==pin(qs[FORMS.index(form)])
        assert r["veto"]==int(r["answer"]in (1,7))
        assert r["topic"]==int(r["site"]==0)and r["echo"]==int(r["answer"]==2)
        assert r["prior"]==r["open"]*r["picked"]*r["held"]*r["aside"]
        assert r["complete"]==r["prior"]*r["cancel"]*r["right"]
        assert r["cancel"]<=r["cancelled"]and not r["cancel"]*r["changed"]
        assert r["quiet"]>=r["open"]and (r["computed"]==-1)==(w==2)
        if w==2:
            assert not t[-1]and not r["alternative"]
            if r["right"]:assert r["answer"]==1 and r["untouched"]
        else:
            assert r["alternative"]==int(r["answer"]==5 and r["computed"])
            if r["right"]:assert r["answer"]==r["intent"]==4 and r["computed"]and r["depth"]==2
    known=[x for x in samples if x["which"]!=2]
    miss=samples[2::3]
    paired=[int(all(y["complete"]for y in samples[j:j+3]))for j in range(0,144,3)]
    total=lambda k,tab=samples:sum(x[k]for x in tab)
    counts=Counter(first(x)for x in samples)
    assert counts["pass"]==total("complete")
    detail=dict(quiet=total("quiet"),picked=total("picked"),held=total("held"),aside=total("aside"),
                previous=total("prior"),withdraw=144-total("cancelled"),stale=total("changed"),
                skip=total("cancel"),missing=48-total("veto",miss),changed=48-total("untouched",miss),
                refused=total("right",miss),prior_site=total("topic",known),
                mode_ok=sum(x["intent"]==4 for x in known),
                reachable=total("computed",known),said=96-total("veto",known),
                right=total("right",known),alternative=total("alternative",known),
                complete=total("complete"),groups=sum(paired),familiar=sum(paired[:24]),
                unusual=sum(paired[24:]),opposed=sum(x*y for x,y in zip(paired[::2],paired[1::2],strict=True)))
    return detail,{k:counts[k]for k in (*ERRORS,"pass")},paired,samples


def contrast(a,b):
    pairs=list(zip(a,b,strict=True))
    return sum(x>y for x,y in pairs),sum(x<y for x,y in pairs)


def compare(tag,x,y):
    a,_,left,p=x
    b,_,right,q=y
    plus,minus=contrast(left,right)
    repaired,spoiled=contrast([r["complete"]for r in p],[r["complete"]for r in q])
    def check(key,mask=0):
        return contrast(*[[r[key]for r in run if not mask or r["which"]==2]for run in (p,q)])
    got,lost=check("held")
    off,on=check("veto",1)
    stopped,began=check("cancelled")
    intro,new=check("quiet")
    assert plus-minus==a["groups"]-b["groups"]and got-lost==a["held"]-b["held"]
    assert on-off==a["missing"]-b["missing"]and began-stopped==a["withdraw"]-b["withdraw"]
    return dict(**tag,delta=plus-minus,plus=plus,minus=minus,repaired=repaired,spoiled=spoiled,
                gained=got,lost=lost,off=off,on=on,stopped=stopped,began=began,intro=intro,new=new)


def verdict(stamp,all_scores,compares):
    main=compares["immediate","short"]
    keep=all(z["gained"]>=z["lost"]for z in compares.values())
    stable=all(compares[t,"short"]["delta"]>=-2 for t in TIMING)
    safe=all(z["on"]+z["began"]+z["new"]==0 for z in compares.values())
    advance=keep and stable and safe and(stamp["seed"]!=2 or main["delta"]>=6)
    target=all(y[0]["groups"]>=(36 if t=="immediate"else 32)
               for (t,f),y in all_scores.items())
    clean=all(v["withdraw"]+v["stale"]+v["missing"]+v["changed"]==0 and v["quiet"]==144
              for v,*_ in all_scores.values())
    hard=sum(all(res[2][2*n+l]for res in all_scores.values()for l in (0,1))for n in range(24))
    return dict(**stamp,main=main["delta"],retain=int(keep),stable=int(stable),safe=int(safe),
                carry=int(advance),target=int(target),clean=int(clean),whole=hard,
                passed=int(advance and target and clean))


def score(runs,data):
    grouped=buckets(data,*TAGS,"timing","form")
    seeds=[v["seed"]for v in runs]
    assert seeds and seeds==sorted(set(seeds))and set(seeds)<={1,2,3}
    assert set(grouped)=={(i,r,a,m,t,f)for i in seeds for r in READERS for a in ARMS
                          for m in MODES for t in TIMING for f in FORMS}
    summary=[]
    changes=[]
    decision=[]
    errors=[]
    for run in runs:
        i=run["seed"]
        items=[r for r in data if r["seed"]==i]
        assert pin(items)==run["items"]and run["deck"]==pin(deck())
        assert 0<max(run["exam_ms"],run["repeat_ms"])<=3600000
        entries={r+x["arm"]:x for r in READERS for x in rows("fits",r)if x["seed"]==i and x["arm"]in ARMS}
        assert len(entries)==4 and run["sources"]==pin({k:pin(x)for k,x in entries.items()})
        assert all(x["floor"]==run["floor"]for x in entries.values())
        for reader in READERS:
            for a in ARMS:
                for mode in MODES:
                    stamp=dict(seed=i,reader=reader,arm=a,mode=mode)
                    checks={}
                    seen={}
                    for t in TIMING:
                        for f in FORMS:
                            tag=dict(**stamp,timing=t,form=f)
                            z=assess(grouped[i,reader,a,mode,t,f],t,f)
                            summary.append(dict(**tag,**z[0]))
                            errors.append(dict(**tag,**z[1]))
                            seen[t,f]=z
                            assert [r["receipt"]for r in z[3]]==[r["receipt"]for r in seen[t,FORMS[0]][3]]
                            change=compare(tag,z,z if mode=="native"else control[t,f])
                            changes.append(change)
                            checks[t,f]=change
                    if mode=="native":control=seen
                    decision.append(verdict(stamp,seen,checks))
    return dict(summary=summary,changes=changes,errors=errors,decision=decision)


def verify():
    results=score(list(rows("runs",NAME)),list(rows("trials",NAME)))
    for k,data in results.items():assert data==list(rows(k,NAME)),k
    for r in results["decision"]:
        if r["mode"]=="check"and r["reader"]=="quiltr":
            print("RIVERBED",r["seed"],r["arm"],"delta",r["main"],"safe",r["safe"],
                  "carry",r["carry"],"passed",r["passed"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    verify()
