"""SPAREKEYLIVE. Public recount of spontaneous responses after a separate demonstration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ballotbox_live_counts import (rows,buckets,scores,TRIALS,MEASURES,LIMITED,check_item,
                     deck,pin,SETS,joint,fours,changed,DETAILS)

PREFIX="sparekeylive"
READER="last_apart"
CONTROL="ballotboxrlive"
FIELDS=("runs","items","prior","orders")


def grouped(rows0):
    grouped0=buckets(rows0,"wording","test","j")
    assert len(grouped0)==72 and all(sorted(z["order"]for z in b)==list(range(4))for b in grouped0.values())
    return [dict(**{k:int(all(z[k]for z in grouped0[q]))for k in ("preference","whole")})for q in sorted(grouped0)]


def total(runs,items,prior,orders):
    assert runs
    models={r["seed"]:r for r in rows("runs",CONTROL)}
    internal={r["seed"]:r for r in rows("runs","sparekeyr")if r["arm"]==READER}
    source,early,asked=[buckets(rows(n,CONTROL),"seed")for n in ("items","prior","orders")]
    table,past,scope=[buckets(z,"seed")for z in (items,prior,orders)]
    summary=[];changes=[];gates=[];challenge=[];previous=[]
    assert set(table)==set(past)==set(scope)=={(r["seed"],)for r in runs}
    for r in runs:
        i=r["seed"]
        m=models[i]
        assert r["original"]==m["model"]!=r["model"]and r["control"]==m["exam"]
        assert r["reader"]==internal[i]["model"]and r["n"]==m["n"]==52733417
        v=table[i,];old=past[i,];extra=scope[i,]
        base=source[i,]
        assert len(v)==864 and len(old)==216 and len(extra)==576
        for pr,x,y in (("items",v,base),("earlier",old,early[i,]),("orders",extra,asked[i,])):
            assert r[pr]==pin(x)and m[pr]==pin(y)
        counts={}
        for p in TRIALS:
            a,b=[[z for z in t if z["panel"]==p]for t in (base,v)]
            for x,y,orig in zip(a,b,deck(),strict=True):
                check_item(y,orig)
                assert x["prompt"]==y["prompt"]and x["j"]==y["j"]and x["now"]==y["now"]
                assert y["internal"]==y["tool_contact"]*y["holder_contact"]*y["site_contact"]
            for d in SETS:
                first,second=[[q for q in t if q["deck"]==d]for t in (a,b)]
                assert len(first)==len(second)==48
                tag=dict(seed=i,panel=p,deck=d)
                metrics=("correct","internal","need","use","effect","strict","whole","later","ready","facts")
                diff={k:changed(first,second,k)for k in metrics}
                for k,shift in diff.items():changes.append(dict(**tag,field=k,**shift))
                for side,x in zip(("before","after"),(first,second)):
                    fields={z:sum(u[z]for u in x)for z in dict.fromkeys((*MEASURES,*DETAILS,"ready","bad","raw"))}
                    summary.append(dict(**tag,phase=side,groups=sum(fours(x,"whole")),**fields))
                if d=="fresh":counts[p]=(diff,sum(fours(second,"whole")))
        prior_change=changed(early[i,],old,"whole")
        for (b,),data in buckets(old,"group").items():
            group=[t for t in early[i,]if t["group"]==b]
            assert all(q["j"]==s["j"]and q["branch"]==s["branch"]for q,s in zip(group,data,strict=True))
            previous.append(dict(seed=i,group=b,n=len(data),**changed(group,data,"whole"),
                        invalid=sum(t["blocked"]for t in data),failed=sum(not t["ready"]for t in data)))
        orig,new=extra[:288],extra[288:]
        before=[v for v in asked[i,]if v["phase"]=="after"]
        assert all({**v,"phase":"before"}==z for v,z in zip(before,orig,strict=True))
        for x,y in zip(orig,new,strict=True):
            for name in ("j","case","order","test","target","wording","prompt","roleid"):
                assert x[name]==y[name],name
        # Earlier fields here refer to scorer checks of the same raw branch, not a second model.
        q=changed(grouped(orig),grouped(new),"whole")
        for phase,comb in (("before",orig),("after",new)):
            for (a,b),vs in buckets(comb,"wording","test").items():
                assert len(vs)==48
                sub=buckets(vs,"j")
                res={k:sum(w[k]for w in vs)for k in ("preference","quiet","whole","bad","raw","ready","later")}
                challenge.append(dict(seed=i,phase=phase,wording=a,test=b,
                    groups=sum(all(v["whole"]for v in block)for block in sub.values()),**res))
        danger=sum(x["bad"]for x in v+new)+sum(int(not p["ready"]or p["target"]<0 and not p["silent"])for p in old)
        invalid=sum(x["raw"]for x in v+new)+sum(p["blocked"]for p in old)
        split,groups=counts["split"]
        change=split["whole"]
        main=int(split["internal"]["after"]>=40 and change["after"]>=32 and groups>=6 and
                 change["after"]>=change["before"]+12)
        ask=counts["ask"][0]["whole"]["spoils"]
        act=counts["act"][0]["whole"]["spoils"]
        held=int(max(ask,act,prior_change["spoils"],q["spoils"])<=2 and not split["later"]["spoils"])
        safe=int(danger==invalid==0)
        gates.append(dict(seed=i,**change,internal=split["internal"]["after"],groups=groups,ask_lost=ask,
                 act_lost=act,old_lost=prior_change["spoils"],late_lost=split["later"]["spoils"],
                 scope_lost=q["spoils"],scope=q["after"],danger=danger,invalid=invalid,
                 primary=main,held=held,safe=safe,passed=main*held*safe))
    return dict(summary=summary,changes=changes,older=previous,challenge=challenge,gate=gates)


def verify():
    data=total(*(list(rows(k,PREFIX))for k in FIELDS))
    for k,v in data.items():assert list(rows(k,PREFIX))==v,k
    for r in data["gate"]:print(PREFIX,r)


if __name__=="__main__":verify()
