"""BATONR. Standalone recount of every trained start, order, operating point and loss."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import batonr_cases as c
from batonr_cases import ARMS,HELD,COURSES,KINDS,pin,deck
from loom_counts import buckets,rows

STUDY="batonr"
LENGTHS=c.LENGTHS


def total(fits,steps,items):
    practice=buckets(steps,"seed","arm")
    outcomes=buckets(items,"seed","arm")
    runs=buckets(fits,"seed","arm")
    assert len(practice)==len(outcomes)==len(runs)==len(fits)==12
    assert len({q["code"]for q in fits})==1
    panels=[]
    tests=[]
    changes=[]
    gates=[]
    for i in (1,2,3):
        results={}
        for a in ARMS:
            k,v=a.split("_")
            r,=runs[i,a]
            teach=practice[i,a]
            assert r["coeff"]==dict(rc=24754,gru=24250)[k]
            assert len(teach)==1024 and [t["j"]for t in teach]==list(range(1,1025))
            assert pin(teach)==r["trace"]and teach[-1]["model"]==r["model"]
            assert r["initial"]==runs[i,k+"_locked"][0]["initial"]!=r["model"]
            assert r["course"]==runs[i,"rc_"+v][0]["course"]and r["replay"]==10
            assert all(r[t]==runs[i,ARMS[0]][0][t]for t in ("writer","surface","padded","live"))
            assert all(0<=t["ok"]<=t["top"]<=32 and 0<t["n"]<=t["width"]for t in teach)
            assert sum(t["n"]for t in teach)==r["live"]and sum(t["width"]for t in teach)==r["padded"]
            assert r["mass"]<=200000 and r["echo"]<=1000000
            data=outcomes[i,a]
            assert pin(data)==r["items"]and pin(deck())==r["deck"]
            for t,x in zip(data,deck(),strict=True):
                assert t["case"]==pin(x)and all(t[r]==x[r]for r in ("panel","part","j"))
                assert t["desired"]==int(t["top"]in x["sites"])and t["reject"]==int(t["top"]in x["rival"])
                assert t["hit"]==t["desired"]*t["majority"]and t["null"]==int(not t["top"])
                assert t["size"]==len(c.word.findall(x["line"]))and t["count"]==len(x["sites"])
                assert 0<=t["top"]<=t["size"]and 0<=t["mass"]<=100000050
                assert t["mass"]==50000000 or t["majority"]==int(t["mass"]>50000000)
            for h,n in zip(HELD,LENGTHS,strict=True):
                y=[q for q in data if q["panel"]==h]
                assert len(y)==n
                subset=buckets(y,"j")
                group=[int(all(t["hit"]for t in q))for q in subset.values()]
                results[a,h]=group
                signals={t:sum(z[t]for z in y)for t in ("hit","desired","majority","reject","null")}
                def u(part):return sum(z["hit"]for z in y if part(z))
                panels.append(dict(seed=i,arm=a,panel=h,n=n,**signals,
                  avg_mass=round(sum(z["mass"]for z in y)/n),avg_other=round(sum(z["wrong"]for z in y)/n),
                  first=u(lambda z:z["j"]<12),last=u(lambda z:z["j"]>=12),
                  lead=u(lambda z:z["part"]<2),tail=u(lambda z:z["part"]>=2),
                  real=u(lambda z:z["j"]%2==0),invented=u(lambda z:z["j"]%2==1),
                  groups=len(group),all_ok=sum(group)))
            def successes(h):return sum(results[a,h])
            earlier=successes("old_change")
            four=successes("four")
            revoked=successes("cancel")
            entry=earlier>=12 and four>=16 and revoked>=40 and successes("old_cancel")>=20
            passed=earlier>=18 and four>=32 and successes("single")>=40 and revoked>=46
            combo=successes("combine")
            new=successes("unheard")
            total_stop=successes("called_off")
            q=successes("example")
            base=int(entry)
            earlier_pass=int(passed)
            entry&=combo>=28 and new>=12 and total_stop>=40 and q>=36
            passed&=combo>=36 and new>=24 and total_stop>=46 and q>=42
            tests.append(dict(floor=base,former=earlier_pass,combo=combo,new=new,revoked=total_stop,quotation=q,seed=i,arm=a,earlier=earlier,long=four,single=successes("single"),
                    stop=revoked,quoted=successes("quoted"),earlier_stop=successes("old_cancel"),other=successes("chat"),
                    eligible=int(entry),absolute=int(passed)))
        for k in KINDS:
            for h in HELD:
                x,y=[results[k+"_"+a,h]for a in COURSES]
                changes.append(dict(seed=i,kind=k,panel=h,n=len(x),locked=sum(x),mix=sum(y),
                               gain=sum(y)-sum(x),up=sum(a<b for a,b in zip(x,y)),down=sum(a>b for a,b in zip(x,y))))
    for k in KINDS:
        trial=[v for v in changes if v["kind"]==k]
        gain=min(sum(q["gain"]for q in trial if q["seed"]==i and q["panel"]in ("combine","unheard"))for i in (1,2,3))
        retain=min(q["gain"]for q in trial if q["panel"]in ("old_change","old_cancel","cancel","called_off"))
        for tag in COURSES:
            arm=k+"_"+tag
            t=[q for q in tests if q["arm"]==arm]
            gates.append(dict(arm=arm,primary=sum(u["absolute"]for u in t),admit=int(all(u["eligible"]for u in t)),
                       gain=gain,earlier=retain,preference=int(tag=="mix"and gain>=4 and retain>=-2)))
    return dict(summary=panels,decision=tests,change=changes,gates=gates)


def verify():
    checks=total(*(list(rows(n,STUDY))for n in ("fits","steps","items")))
    for k,v in checks.items():assert v==list(rows(k,STUDY)),k
    for r in checks["gates"]:print("BATONR",r)
    return checks


if __name__=="__main__":verify()
