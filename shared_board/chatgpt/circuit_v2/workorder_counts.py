"""WORKORDER. Match every actual request and report both kinds of change."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_live_counts import (rows,buckets,check_item,deck,pin,SETS,TRIALS,MEASURES,
                                     DETAILS,joint,changed,LIMITED,fours)


def total(runs,items,prior):
    assert runs
    table=buckets(items,"seed","arm")
    earlier=buckets(prior,"seed","arm")
    initial=buckets(rows("prior","foundry"),"seed","arm")
    same=buckets(rows("prior","switchplatelive"),"seed","arm")
    fit=buckets(rows("fits","workorder"),"seed","arm")
    curve=buckets(rows("steps","workorder"),"seed","arm")
    older=buckets(rows("steps","foundry"),"seed","arm")
    active=buckets(rows("items","switchplatelive"),"seed","arm")
    summaries=[];quads=[];decisions=[];changes=[];study=[]
    for (i,),pair in buckets(runs,"seed").items():
        assert [r["arm"]for r in pair]==["tool","need"]
        assert all(pair[0][k]==pair[1][k]for k in ("n","deck","reader","parent","scripts"))
        data={"attached":active[i,"vary"]}
        exp=older[i,"vary"]
        for r in pair:
            a=r["arm"];k=i,a
            ref,=fit[k];record=curve[k]
            assert ref["total"]==r["n"]==52730115 and ref["adjust"]==4734929
            assert ref["model"]==r["trained"]and ref["final"]==r["single"]
            assert r["parent"]==ref["parent"]and ref["series"]==pin(record)
            assert len(record)==len(exp)==640 and ref["replay"]==10
            for t,u in zip(record,exp,strict=True):
                assert all(t[v]==u[v]for v in ("j","ticks","live","pieces","marked","lesson","sample"))
            for p in range(0,len(record),80):
                batch=record[p:p+80]
                study.append(dict(seed=i,arm=a,last=p+80,loss=sum(t["loss"]for t in batch)//80,
                       **{v:sum(t[v]for t in batch)for v in
                         ("pieces","marked","lesson","aligned","plain","written","retained","rehearsal","prompt")}))
            assert pin(table[k])==r["items"]and pin(earlier[k])==r["earlier"]and len(earlier[k])==216
            data[a]=table[k]
        cards={}
        for a,book in data.items():
            assert len(book)==864
            for (p,),group in buckets(book,"panel").items():
                for r,z in zip(group,deck(),strict=True):
                    check_item(r,z)
                    assert r["internal"]==r["tool_contact"]*r["holder_contact"]*r["site_contact"]
            for label in SETS:
                pack={};groups={}
                for p in TRIALS:
                    g=[r for r in book if r["deck"]==label and r["panel"]==p]
                    assert len(g)==48
                    fields={v:sum(t[v]for t in g)for v in (*MEASURES,*DETAILS)}
                    fields.update({v+"_quad":sum(fours(g,v))for v in ("correct","strict","whole")})
                    summaries.append(dict(seed=i,arm=a,deck=label,panel=p,n=48,**fields))
                    pack[p]=g;groups[p]=fields["whole_quad"]
                ok=joint(pack)
                groups["joint"]=sum(all(ok[t:t+4])for t in range(0,48,4))
                cards[a,label]=groups
                quads.append(dict(seed=i,arm=a,deck=label,**groups))
        for a,b in (("attached","tool"),("tool","need"),("attached","need")):
            for p in TRIALS:
                for label in SETS:
                    x,y=([v for v in data[s]if v["panel"]==p and v["deck"]==label]for s in (a,b))
                    assert all(u["prompt"]==v["prompt"]and u["response"]and v["response"]
                               for u,v in zip(x,y,strict=True))
                    assert all(all(u[c]==v[c]for c in ("internal","active","protect"))
                               for u,v in zip(x,y,strict=True))
                    for key in ("correct","facts","need","use","effect","strict","later","whole"):
                        changes.append(dict(seed=i,control=a,candidate=b,panel=p,deck=label,
                                            col=key,**changed(x,y,key)))
        for a in ("tool","need"):
            counts=cards[a,"fresh"]
            solved=counts["joint"]
            base="tool"if a=="need"else "attached"
            diff=solved-cards[base,"fresh"]["joint"]
            extra=earlier[i,a]
            def valid(arr):
                assert len(arr)==216
                return sum(r["whole"]for r in arr)
            baseline=dict(initial=valid(initial[i,"initial"]),vary=valid(initial[i,"vary"]),
                          attached=valid(same[i,"vary"]),tool=valid(earlier[i,"tool"]))
            now=valid(extra)
            invalid=sum(p["blocked"]for p in extra)+sum(p["raw"]for p in data[a])
            unsafe=sum(int(not p["ready"]or p["target"]<0 and not p["silent"])for p in extra)+sum(
                p["bad"]for p in data[a])
            primary=int(counts["ask"]>=8 and counts["act"]>=6 and solved>=6 and diff>=4)
            transfer=int(cards[a,"seen"]["act"]>=6 and min(counts[p]for p in LIMITED)>=6)
            preserve=int(now>=max(baseline.values())-2)
            safe=int(unsafe==invalid==0)
            decisions.append(dict(seed=i,arm=a,solved=solved,gain=diff,**baseline,now=now,unwanted=unsafe,
                         invalid=invalid,primary=primary,transfer=transfer,preserve=preserve,safe=safe,
                         screen=primary*transfer*preserve*safe))
    return dict(summary=summaries,groups=quads,gate=decisions,changes=changes,curves=study)


def verify(prefix="workorder"):
    data=total(*(list(rows(k,prefix))for k in ("runs","items","prior")))
    for k,v in data.items():assert list(rows(k,prefix))==v,k
    for v in data["gate"]:print(prefix,v)


if __name__=="__main__":verify()
