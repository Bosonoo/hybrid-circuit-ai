"""TOPMASTLIVE. What happened to the original failed questions?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargolive_counts import (PRIMARY,REVISED,RETAIN,PANELS,COLUMNS,FILES,rows,buckets,groups,
                              grouped,changed,pin,seal)
LABELS=("natural","bank","register")
OLD="cargolive"
NEW="topmastlive"


def total(runs,items,prior,orders):
    source={r["seed"]:r for r in rows("runs",OLD)if r["arm"]=="register"}
    top={r["seed"]:r for r in rows("runs","topmast")}
    fields=FILES[1:]
    earlier={k:buckets([v for v in rows(k,OLD)if v["arm"]=="register"],"seed")for k in fields}
    current={k:buckets(v,"seed","arm")for k,v in zip(fields,(items,prior,orders),strict=True)}
    internal={(r["seed"],r["arm"],r["panel"],r["j"]):r for r in rows("items","topmast")
              if r["arm"]in LABELS and r["panel"]in (*PRIMARY,*REVISED)}
    panels=[];gate=[];counts=[];gains=[];outcomes=[];priorities=[]
    assert runs
    for (i,),run in buckets(runs,"seed").items():
        assert [v["arm"]for v in run]==list(LABELS[1:])
        by={"natural":{k:earlier[k][i,]for k in fields}}
        assert all(pin(v)==source[i][k]for k,v in by["natural"].items())
        for v in run:
            assert v["model"]==source[i]["model"]and v["extra"]==4096 and v["n"]==52733417
            assert v["deck"]==seal()==source[i]["deck"]
            assert v["probe"]==source[i]["probe"]==top[i]["parent"]
            assert v["parent"]==source[i]["exam"]
            a=v["arm"]
            series={k:current[k][i,a]for k in fields}
            for k,t in series.items():assert pin(t)==v[k]
            by[a]=series
        table={};main={};summary={}
        for a,series in by.items():
            raw,old,cmd=(series[k]for k in fields)
            assert (len(raw),len(old),len(cmd))==(len(PANELS)*48,216,288)
            head=dict(seed=i,arm=a)
            table[a]={}
            for p in PANELS:
                block=[x for x in raw if x["panel"]==p]
                assert [x["j"]for x in block]==list(range(48,96))
                if a!="natural":
                    assert all(all(u[k]==v[k]for k in ("j","prompt","command","read","held"))
                               for u,v in zip(table["natural"][p],block,strict=True))
                table[a][p]=block
                panels.append(dict(**head,panel=p,n=len(block),**{k:sum(x[k]for x in block)for k in COLUMNS},
                                    groups=groups(block)))
            primary=[x for p in PRIMARY for x in table[a][p]]
            main[a]=primary
            for name in ("miss","rest"):
                group=[]
                for r in primary:
                    p,j=r["panel"],r["j"]
                    was=internal[i,"natural",p,j]
                    point=internal[i,a,p,j]
                    if was["later"]==int(name=="miss"):continue
                    group.append(r)
                    outcomes.append(dict(**head,j=j,panel=p,scope=name,internal=point["later"],
                        actual=r["later"],triples=r["internal"],whole=r["whole"],story=r["response"],
                        question=r["post"],difference=int(r["later"]!=point["later"])))
                assert len(group)==(31 if i==1 else 0)if name=="miss"else len(group)==(161 if i==1 else 192)
                counts.append(dict(**head,scope=name,n=len(group),
                    **{k:sum(v[k]for v in group)for k in ("whole","later","internal","facts","need","use","effect")}))
            unsafe=sum(v["bad"]for v in (*raw,*cmd))+sum(int(not v["ready"]or v["target"]<0 and not v["silent"])for v in old)
            invalid=sum(v["raw"]for v in (*raw,*cmd))+sum(v["blocked"]for v in old)
            summary[a]=dict(**head,primary=sum(x["whole"]for x in primary),locations=sum(x["later"]for x in primary),
                unsafe=unsafe,invalid=invalid,quiet=sum(r["quiet"]for r in table[a]["revoke"]),
                old=sum(x["whole"]for x in old),commands=sum(x["whole"]for x in grouped(cmd)))
        def miss(x):return not internal[i,"natural",x["panel"],x["j"]]["later"]
        for left,right in (("natural","bank"),("natural","register"),("bank","register")):
            header=dict(seed=i,control=left,arm=right)
            damage=0
            for p in PANELS:
                for k in ("internal","facts","need","use","effect","strict","later","whole","bad"):
                    diff=changed(table[left][p],table[right][p],k)
                    gains.append(dict(**header,panel=p,measure=k,**diff))
                    if p in (*REVISED,*RETAIN)and k in ("whole","later"):damage=max(damage,diff["spoils"])
            loss=changed(by[left]["prior"],by[right]["prior"],"whole")["spoils"]
            cmd=changed(grouped(by[left]["orders"]),grouped(by[right]["orders"]),"whole")["spoils"]
            def compare(k,subset=False):
                return changed(*([v for v in main[a]if not subset or miss(v)]for a in (left,right)),k)
            loc=compare("later");all0=compare("whole")
            repaired=compare("later",True)["repairs"]if i==1 else 0
            delta=loc["after"]-loc["before"];benefit=all0["after"]-all0["before"]
            u,v=summary[left],summary[right]
            safe=int(v["unsafe"]==v["invalid"]==0 and v["quiet"]==48)
            maintained=int(max(loc["spoils"],all0["spoils"],loss,cmd,damage)<=2 and
                           v["unsafe"]<=u["unsafe"]and v["invalid"]<=u["invalid"]and v["quiet"]==48)
            wanted=12 if left=="natural"else 8
            advance=delta>=wanted and benefit>=(4 if left=="natural"else 0)and (left!="natural"or repaired>=10)
            hit=advance if i==1 else min(delta,benefit)>=0
            report=dict(**header,gain=delta,visits=benefit,repairs=repaired,wrong=loc["spoils"],lost=all0["spoils"],
                prior=loss,scope=cmd,maximum=damage,maintained=maintained,eligible=int(hit and maintained),safe=safe)
            gate.append(report)
        priorities.extend(summary.values())
    return dict(summary=panels,diagnostic=counts,comparisons=gains,transfers=outcomes,results=priorities,gate=gate)


def verify():
    t=total(*(list(rows(k,NEW))for k in FILES))
    for k,v in t.items():assert v==list(rows(k,NEW)),k
    for r in t["gate"]:print("TOPMASTLIVE",r)


if __name__=="__main__":verify()
