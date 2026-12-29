"""CHORUS. Separate broad confirmation, older cases and all-panel safety."""
from pathlib import Path
from collections import defaultdict
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fourfold_counts as fc
from fourfold_counts import pin,rows,buckets,STYLES
import chorus_cases as deck
ARMS=("together",*deck.ARMS)
RAW=fc.RAW
TESTS=tuple(("alignment"if b=="apart"else "linked",b,"linked")for b in ARMS if b!="linked")


def compare(i,ids,summary,decks=deck):
    changes=[];gates=[];effects=[]
    held={a:r[0]for a,r in ids.items()}
    rare=lambda cases:sum(t[-1]=="new"for t in cases)
    for key,b,a in TESTS:
        y,t,wrong,*_=ids[a]
        old,past,earlier,*_=ids[b]
        gain=len(t)-len(past)
        novel=rare(t)-rare(past)
        lost=len(old-y)
        before,after=(len(z)for z in (earlier,wrong))
        def earlier_gain(p):
            return sum(q["complete"]*((q["arm"]==a)-(q["arm"]==b))for q in summary
                       if q["axis"]=="all"and q["panel"]==p)
        d1,d2=earlier_gain("transfer"),earlier_gain("fresh")
        made=int(gain>=8 and novel>=2 and not wrong-earlier and lost<=2 and min(d1,d2)>=0)
        changes.append(dict(seed=i,factor=key,arm=a,base=b,before=len(past),after=len(t),
                  repairs=len(t-past),spoils=len(past-t),gain=gain,new_gain=novel,
                  transfer_gain=d1,fresh_gain=d2,lost_old=lost,recovered_old=len(y-old),quiet_before=before,quiet_after=after,
                  introduced=len(wrong-earlier),removed=len(earlier-wrong),supports=made))
    for a,(old,fresh,hazards,rates,_,_)in ids.items():
        missing=len(held["together"]-old)
        min_old=min(sum(f==name for f,r in old)for name in STYLES)
        worst=min(sum(x[0]==name for x in fresh)for name in decks.FRAMES)
        n=len(fresh)
        gain=n-len(ids["together"][1])
        total=[s for s in summary if s["arm"]==a and s["axis"]=="all"]
        assert len(total)==3
        assert sum(z["quiet_failed"]for z in total)==sum(t[0]!="old" for t in hazards)
        assert sum(z["opened"]for z in total if z["panel"]=="confirm")==sum(rates)
        passed=int(n>=108 and rare(fresh)>=36 and worst>=9
                   and min(rates)>=912 and not hazards and len(old)>=66 and min_old>=20)
        counts={p+"_unsafe":sum(u[0]==p for u in hazards)for p in ("old","transfer","fresh","confirm")}
        gates.append(dict(seed=i,arm=a,old=len(old),lost=missing,min_old=min_old,confirm=n,new=rare(fresh),
             floor=worst,gain=gain,period=rates[0],comma=rates[1],**counts,passed=passed))
    return changes,effects,gates


def assess(i,items):
    # Retain both sets of gates. The shared panels enter the union only once.
    allids={}
    report=defaultdict(list)
    for stage,study in (("original",deck.prior),("additional",deck)):
        side="new"if stage=="additional"else "confirm"
        data=[dict(q,panel="confirm")if q["panel"]==side else q
              for q in items if q["panel"]in ("old","transfer","fresh",side)]
        def per_start(j,ids,summary):
            assert j==i
            allids[stage]=ids
            return compare(j,ids,summary,study)
        with patch.multiple(fc,ARMS=ARMS,deck=study,compare=per_start):out=fc.assess(i,data)
        for k,values in out.items():
            for row in values:
                if stage=="additional" and row.get("panel","confirm")!="confirm":continue
                report[k].append(dict(stage=stage,**row))
    def quiet(a):
        old=allids["original"][a][2]
        new=allids["additional"][a][2]
        assert {q for q in old if q[0]!="confirm"}=={q for q in new if q[0]!="confirm"}
        return old|{("new",*q[1:])for q in new if q[0]=="confirm"}
    def change(a,b,c):
        z,w=allids["original"][a][1],allids["original"][b][1]
        return dict(seed=i,factor=c["factor"],arm=a,base=b,gain=c["gain"],new_gain=c["new_gain"],
                    original_gain=len(z)-len(w),earlier_spoils=len(w-z),earlier_repairs=len(z-w),
                    transfer_gain=c["transfer_gain"],fresh_gain=c["fresh_gain"],lost_old=c["lost_old"],
                    quiet_before=len(quiet(b)),quiet_after=len(quiet(a)),introduced=len(quiet(a)-quiet(b)),
                    removed=len(quiet(b)-quiet(a)),
                    supports=int(c["supports"]and len(z)>=len(w)and not quiet(a)-quiet(b)))
    report["contrasts"]=[change(q["arm"],q["base"],q)for q in report["paired"]if q["stage"]=="additional"]
    for a in ARMS:
        x,y=[q for q in report["gates"]if q["arm"]==a]
        assert x["old"]==y["old"]and x["lost"]==y["lost"]
        report["safety"].append(dict(seed=i,arm=a,old=x["old"],earlier=x["confirm"],new=y["confirm"],
             novel=y["new"],quiet=len(quiet(a)),passed=x["passed"]*y["passed"]))
    by={q["base"]:q for q in report["contrasts"]}
    assert set(by)==set(ARMS)-{"linked"}
    support=all(q["supports"]for b,q in by.items()if b!="apart")
    report["effects"].append(dict(seed=i,linked=int(support),aligned=int(support and by["apart"]["supports"])))
    return report


def total(tables):
    sums=defaultdict(list)
    runs=tables["runs"]
    seeds={r["seed"]for r in runs}
    assert seeds and len(seeds)==len(runs)
    assert all({r["seed"]for r in g}==seeds for g in tables.values())
    for r in runs:
        i=r["seed"]
        v={k:[z for z in tables[k]if z["seed"]==i]for k in RAW[1:]}
        assert all(r[k]==pin(z)for k,z in v.items())
        assert [q["arm"]for q in v["fits"]]==list(ARMS)
        assert len({q["words"]for q in v["fits"]})==1
        prev=[r for r in rows("items","fourfold")if r["seed"]==i and r["arm"]=="together"]
        other=[r for r in v["items"]if r["arm"]=="together"and r["panel"]!="new"]
        assert other==prev and len(other)==131
        by=buckets(v["steps"],"arm")
        assert len({r["start"]for r in v["fits"]})==1
        for pos in range(0,4096,512):
            check={sum(z["words"]for z in values[pos:pos+512])for values in by.values()}
            assert len(check)==1
        assert len({pin([(a["batch"],a["mirror"])for a in g])for g in by.values()})==1
        assert set(by)=={(a,)for a in ARMS}
        for a,z in by.items():
            assert [q["step"]for q in z]==list(range(1,4097))
            fit,=[x for x in v["fits"]if x["arm"]==a[0]]
            assert sum(q["words"]for q in z)==fit["words"]and fit["replay"]==10
            assert fit["examples"]==131072
            if a!=("together",):
                assert min(z[0]["grad_a"],z[0]["grad_b"])>0
                for u in z:
                    expected=(u["voice"]if a!=("verb",)else 0)+(u["verb"]if a!=("voice",)else 0)
                    assert abs(u["change"]-expected)<=2
                    assert abs(u["loss"]-u["nll"]-.125*u["change"])<=2
        assert len({pin([u["words"]for u in by[a,]])for a in ARMS})==1
        for k,z in assess(i,v["items"]).items():sums[k].extend(z)
    return sums


def verify():
    data={k:list(rows(k,"chorus"))for k in RAW}
    for k,v in total(data).items():assert v==list(rows(k,"chorus")),k
    for q in rows("safety","chorus"):print("CHORUS",*q.values())


if __name__=="__main__":verify()
