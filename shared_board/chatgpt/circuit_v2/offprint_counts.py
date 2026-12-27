"""OFFPRINT. Standalone recount of every trained start, order, operating point and loss."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import offprint_cases as c
from offprint_cases import ARMS,HELD,COURSES,KINDS,pin,deck
from loom_counts import buckets,rows

STUDY="offprint"
LENGTHS=c.LENGTHS


def total(fits,steps,items):
    practice=buckets(steps,"seed","arm")
    outcomes=buckets(items,"seed","arm")
    runs=buckets(fits,"seed","arm")
    assert len(practice)==len(outcomes)==len(runs)==len(fits)==12
    assert len({q["code"]for q in fits})==1
    prior=buckets(rows("fits","batonr"),"seed","arm")
    before=buckets(rows("summary","batonr"),"seed","arm","panel")
    access=buckets(rows("decision","batonr"),"seed","arm")
    bench=buckets([v for v in rows("history",STUDY)if v["source"]=="footlightsr"and v["panel"]=="lines"],"seed","arm")
    original=buckets(rows("fits","crossfade"),"seed","arm")
    panels=[]
    tests=[]
    changes=[]
    gates=[]
    for i in (1,2,3):
        results={}
        for a in ARMS:
            k,v=a.split("_")
            r,=runs[i,a]
            earlier,=original[i,a]
            assert all(earlier[z]==r[z]for z in ("writer","surface","parent","initial","coeff","live","padded"))
            assert earlier["course"]!=r["course"]
            teach=practice[i,a]
            assert r["coeff"]==dict(rc=30640,gru=29176)[k]
            assert len(teach)==768 and [t["j"]for t in teach]==list(range(1,769))
            assert pin(teach)==r["trace"]and teach[-1]["model"]==r["model"]
            assert r["initial"]==runs[i,k+"_sum"][0]["initial"]!=r["model"]
            assert r["course"]==runs[i,"rc_"+v][0]["course"]and r["replay"]==10
            assert all(r[t]==runs[i,ARMS[0]][0][t]for t in ("writer","surface","padded","live"))
            assert all(0<=t["ok"]<=t["top"]<=32 and 0<t["n"]<=t["width"]for t in teach)
            assert sum(t["n"]for t in teach)==r["live"]and sum(t["width"]for t in teach)==r["padded"]
            assert max(r[t]for t in ("mass","cut","swap","off","exchange"))<=200000
            ancestor,=prior[i,k+"_mix"]
            assert r["parent"]==ancestor["model"]and r["surface"]==ancestor["surface"]
            assert r["course"]==runs[i,"rc_sum"][0]["course"]
            data=outcomes[i,a]
            mates=buckets(data,"panel","j","part")
            assert pin(data)==r["items"]and pin(deck())==r["deck"]
            for idx,(t,x)in enumerate(zip(data,deck(),strict=True)):
                assert t["case"]==pin(x)and all(t[r]==x[r]for r in ("panel","part","j"))
                assert t["desired"]==int(t["top"]in x["sites"])and t["reject"]==int(t["top"]in x["rival"])
                assert t["hit"]==t["desired"]*t["majority"]and t["null"]==int(not t["top"])
                assert t["size"]==len(c.word.findall(x["line"]))and t["count"]==len(x["sites"])
                assert 0<=t["top"]<=t["size"]and 0<=t["mass"]<=100000050
                assert t["mass"]==50000000 or t["majority"]==int(t["mass"]>50000000)
                for u in ("swap_","cut_","off_","donor_"):
                    assert t[u+"hit"]==int(t[u+"top"]in x["sites"]and t[u+"majority"])
                    assert 0<=t[u+"top"]<=t["size"]and t[u+"null"]==int(t[u+"top"]==0)
                    assert t[u+"mass"]==50000000 or t[u+"majority"]==int(t[u+"mass"]>50000000)
                if t["panel"]in ("lines","easy","phrasing"):
                    twin,=mates[t["panel"],t["j"],t["part"]^1]
                    assert t["swap_top"]==twin["top"]and t["swap_reject"]==twin["desired"]
                    assert abs(t["swap_mass"]-twin["wrong"])<=2000
                    assert t["cut_top"]==twin["cut_top"]
                    partner,=mates[t["panel"],t["j"],t["part"]^2]
                    assert partner["case"]!=t["case"]
                    assert t["donor_reject"]==int(t["donor_top"]in x["rival"])
                else:assert t["swap_hit"]==t["hit"]and t["swap_top"]==t["top"]
            for h,n in zip(HELD,LENGTHS,strict=True):
                y=[q for q in data if q["panel"]==h]
                assert len(y)==n
                subset=buckets(y,"j")
                group=[int(all(t["hit"]for t in q))for q in subset.values()]
                results[a,h]=group
                dropped=[int(all(t["cut_hit"]for t in q))for q in subset.values()]
                donor=[int(all(t["swap_hit"]for t in q))for q in subset.values()]
                results[a,h,"cut"]=dropped
                if h in ("lines","easy","phrasing"):
                    # With no marks the two opposite answers see the same thing.
                    # Swapping real marks can rescue a consistently reversed rule.
                    assert not any(dropped)
                    assert not any(u and v for u,v in zip(group,donor,strict=True))

                off=sum(int(all(t["off_hit"]for t in q))for q in subset.values())
                before_ok=sum(t["hit"]for t in y)
                transfer=sum(t["hit"]and t["donor_reject"]and t["donor_wrong"]>50000000 for t in y)
                results[a,h,"return"]=(off,before_ok,transfer)
                signals={t:sum(z[t]for z in y)for t in ("hit","desired","majority","reject","null")}
                def u(part):return sum(z["hit"]for z in y if part(z))
                panels.append(dict(seed=i,arm=a,panel=h,n=n,off=off,transfer=transfer,**signals,
                  avg_mass=round(sum(z["mass"]for z in y)/n),avg_other=round(sum(z["wrong"]for z in y)/n),
                  first=u(lambda z:z["j"]<12),last=u(lambda z:z["j"]>=12),
                  lead=u(lambda z:z["part"]<2),tail=u(lambda z:z["part"]>=2),
                  real=u(lambda z:z["j"]%2==0),invented=u(lambda z:z["j"]%2==1),
                  groups=len(group),all_ok=sum(group),cut=sum(dropped),swap=sum(donor),
                  change=sum(t["top"]!=t["swap_top"]for t in y),loss=sum(m>n for m,n in zip(group,dropped,strict=True)),
                  repair=sum(m<n for m,n in zip(group,dropped,strict=True))))
            def successes(h):return sum(results[a,h])
            past={p:successes(p)-before[i,k+"_mix",p][0]["all_ok"]for p in c.old.HELD}
            preserved=min(past.values())
            entry=min(successes("old_change")-12,successes("old_cancel")-20,successes("four")-16,
                      successes("cancel")-40,successes("combine")-28,successes("unheard")-12,
                      successes("called_off")-40,successes("example")-36)>=0
            comparable=int(access[i,k+"_mix"][0]["eligible"])
            tests.append(dict(seed=i,arm=a,**{p:successes(p)for p in HELD},
                cut=sum(results[a,"lines","cut"]),old_loss=preserved,earlier=comparable,entry=int(entry)))
            off,live,transfer=results[a,"lines","return"]
            baseline=bench[i,k+"_edges"][0]["upper"]
            row=tests[-1]
            reaches=min(row[p]for p in ("period","after","phrasing"))>=20
            isolated=row["easy"]>=36 and row["lines"]>=24 and row["lines"]>=baseline+16 and reaches
            effect=min(row["lines"]-row["cut"],row["lines"]-off)>=12
            safety=row["revoked"]>=46 and row["only"]>=44 and row["title"]>=40
            routing=live>=96 and 2*transfer>=live
            admitted=isolated and safety and effect and entry and preserved>=-2
            gates.append(dict(seed=i,arm=a,live=live,transfer=transfer,off=off,before=baseline,
                choice=int(isolated),safety=int(safety),routing=int(routing),effect=int(effect),author=int(admitted)))
        for k in KINDS:
            for h in HELD:
                x,y=[results[k+"_"+a,h]for a in COURSES]
                changes.append(dict(seed=i,kind=k,panel=h,n=len(x),plus=sum(x),product=sum(y),
                              gain=sum(y)-sum(x),up=sum(a<b for a,b in zip(x,y)),down=sum(a>b for a,b in zip(x,y))))
            base,more=(next(r for r in tests if r["arm"]==k+"_"+arm and r["seed"]==i)for arm in COURSES)
            lead=min(more[p]-base[p]for p in ("lines","easy"))
            for g in gates:
                if g["seed"]==i and g["arm"].split("_")[0]==k:
                    g["extra"]=int(g["arm"].endswith("product")and lead>=8)
    return dict(summary=panels,decision=tests,change=changes,gates=gates)


def verify():
    checks=total(*(list(rows(n,STUDY))for n in ("fits","steps","items")))
    for k,v in checks.items():assert v==list(rows(k,STUDY)),k
    for r in checks["gates"]:print("OFFPRINT",r)
    return checks


if __name__=="__main__":verify()
