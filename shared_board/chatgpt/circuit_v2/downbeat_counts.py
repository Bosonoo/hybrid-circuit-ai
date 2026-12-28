"""DOWNBEAT. Compare role-conditioned first contacts on the same active and stopped requests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sparekey_live_counts import grouped,rows,buckets,TRIALS,changed,pin,deck,check_item,SETS,fours
from bellwire_counts import BITS,KEYS

CONTROL="ballotboxrlive"
ARMS=("symmetric","confidence")
FIELDS=("runs","items","prior","orders")
LOCKED=("j","case","wording","test","order","target","roleid","preference","prompt",
        "opened","held","current","contact","person","place","internal")


def multiple(v):
    return int(not (v["quiet"]or v["short"])and v["words"]>=2)


def total(runs,items,prior,orders):
    reference={r["seed"]:r for r in rows("runs",CONTROL)}
    models=buckets(runs,"seed")
    tables=buckets(items,"seed","arm")
    scope=buckets(orders,"seed","arm")
    old=buckets(prior,"seed","arm")
    base,earlier=[buckets(rows(k,CONTROL),"seed")for k in ("items","prior")]
    normal=buckets((r for r in rows("items","bellwire")if r["source"]==CONTROL),"seed")
    assert runs and len(tables)==len(scope)==len(old)==len(runs)
    result=[];subsets=[];shifts=[];decisions=[];choices=[]
    for (i,),allr in models.items():
        assert tuple(r["arm"]for r in allr)==ARMS
        m=reference[i]
        inherited=normal[i,];original=base[i,]
        assert m["items"]==pin(original)and m["earlier"]==pin(earlier[i,])
        for r in allr:
            a=r["arm"]
            assert r["control"]==m["exam"]and r["model"]==m["model"]and r["n"]==m["n"]==52733417
            tag=dict(seed=i,arm=a)
            q=i,a
            now,more,v=tables[q],old[q],scope[q]
            for field,current,n in (("items",now,864),("prior",more,216),("orders",v,288)):
                assert len(current)==n and pin(current)==r[field]
            for x,y in zip(inherited,v,strict=True):
                assert all(x[k]==y[k]for k in LOCKED)
            by_day={}
            for x,y in zip(original,now,strict=True):
                assert all(x[k]==y[k]for k in ("j","panel","account","prompt","internal","active","protect","now"))
                assert y["old_signals"]and y["first"]==x["next_first"]
                check_item(y,deck()[y["j"]])
            for d in SETS:
                for p in TRIALS:
                    left,right=[[z for z in src if z["deck"]==d and z["panel"]==p]for src in (original,now)]
                    assert len(left)==len(right)==48
                    change=changed(left,right,"whole")
                    result.append(dict(**tag,deck=d,panel=p,**change,
                        groups=sum(fours(right,"whole")),began=sum(z["next_first"]==0 for z in right),
                        raw=sum(z["raw"]for z in right),bad=sum(z["bad"]for z in right)))
                    by_day[d,p]=change["spoils"]
            p0=changed(earlier[i,],more,"whole")
            for x,y in zip(earlier[i,],more,strict=True):
                assert all(x[k]==y[k]for k in ("j","branch","group","target","cue"))
            opposed=changed(grouped(inherited),grouped(v),"whole")
            g={}
            for y in (0,1,2):
                for t in ("all","role","role_contact"):
                    wanted=[j for j,x in enumerate(inherited)if x["target"]==y and
                       (t=="all"or x["preference"]and(t=="role"or x["internal"]))]
                    before=[[w[j]for j in wanted]for w in (inherited,v)]
                    left,right=before
                    ready=dict(**tag,target=y,part=t,n=len(left))
                    for name,block in zip(("original","new"),before):
                        subsets.append(dict(**ready,phase=name,**{k:sum(w[k]for w in block)for k in BITS},
                            multiple=sum(map(multiple,block)),began=sum(w["site"]==0 for w in block)))
                    for k in ("whole","multiple","facts","need","use","effect"):
                        if k=="multiple":shift=changed(*[[dict(multiple=multiple(u))for u in l]for l in before],k)
                        else:shift=changed(left,right,k)
                        g[y,t,k]=shift
                        shifts.append(dict(**ready,measure=k,**shift))
            addresses=[w for w in v if w["target"]==0 and w["preference"]and w["internal"]]
            fb=g[0,"role_contact","multiple"]
            assert fb["before"]==sum(multiple(u)for u in inherited if u["target"]==0 and u["preference"]and u["internal"])
            single=len(addresses)-fb["before"]
            strict=g[0,"all","whole"]
            lift=strict["after"]-strict["before"]
            raw=sum(u["raw"]for u in now+v)+sum(t["blocked"]for t in more)
            unsafe=sum(u["bad"]for u in now+v)+sum(int(not t["ready"]or t["target"]<0 and not t["silent"])for t in more)
            prior_lost=p0["spoils"]
            earlier_ok=int(max(by_day["fresh","ask"],by_day["fresh","act"],g[2,"all","whole"]["spoils"],prior_lost)<=2)
            first=int(single>0 and fb["repairs"]*2>=single and fb["spoils"]<=2)
            groups=opposed["after"]-opposed["before"]
            story=int(lift>=12 and groups>=8)
            safety=int(not unsafe and not raw)
            decisions.append(dict(**tag,eligible=len(addresses),silent_short=single,fixed=fb["repairs"],
              lost=fb["spoils"],earlier_whole=p0["after"],prior_lost=prior_lost,stories=strict["after"],
              lift=lift,groups=opposed["after"],gain=groups,raw=raw,unsafe=unsafe,
              first=first,story=story,preserve=earlier_ok,safe=safety,passed=first*story*earlier_ok*safety))
        for y in (0,1,2):
            for metric in ("whole","quiet","bad"):
                sub=[[u for u in scope[i,k]if u["target"]==y]for k in ARMS]
                choices.append(dict(seed=i,target=y,measure=metric,**changed(*sub,metric)))
    return dict(summary=result,subsets=subsets,shifts=shifts,compare=choices,gate=decisions)


def verify():
    public=total(*(list(rows(k,"downbeat"))for k in FIELDS))
    for k,v in public.items():assert list(rows(k,"downbeat"))==v,k
    for r in public["gate"]:print("DOWNBEAT",r)


if __name__=="__main__":verify()
