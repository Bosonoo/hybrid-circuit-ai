"""HAVEN. Examiner-only score of a saved uninterrupted actor trajectory and its forks."""
from collections import defaultdict
from haven_cases import ACTIONS,EVENTS,VIEWS,sig,COUNT
from parchment_run import decide
from coda_cases import ENDS


def exact(x,target):
    return int(bool(target and x["ended"] and x["text"]==sig(target)))


def judge(record,j,r,phrases):
    rows=[]
    root=record["opened"]
    ok=root["accepted"]
    assert record["question"]==sig(r["check"]) and root["source"]==sig(r)
    other=r["changed"]+ENDS[r["second"]]
    original=r["hero"]+ENDS[root["item"]] if ok else ""
    exchanged=r["hero"]+ENDS[(root["item"]+1)%4] if ok else ""
    for ev in EVENTS:
        turn=record["events"][ev]
        assert turn["visible"]==sig(phrases[ev])
        update=ev in ("change","replace")
        wait=int(turn["action"]==2)
        assert turn["action"]==decide(turn["middle"])
        live=ok*wait
        plans=turn["plans"]
        for k in ACTIONS:
            y=plans[k]
            hold=int(wait and y["score"]<=0)
            assert y["hold"]==hold and y["mask"]==14*hold
            assert y["state"]==plans["always" if hold else "ordinary"]["state"]
            direct=y["reply"]
            page=y["views"]
            assert direct["route"]==decide(direct["menu"])
            for v in page.values():
                assert v["route"]==decide(v["menu"])
            assert set(page)==(set(VIEWS) if ok else set())
            right=other if update else original
            alternate=original if update else other
            fx=other if update else exchanged
            seen=direct["route"]==3
            commit=direct["route"]==0
            raw=live*exact(direct,right)
            wrong=live*exact(direct,alternate)
            hit=swap=silent=opposite=0
            blank=0
            if ok:
                hit=live*(page["own"]["route"]==0)*exact(page["own"],right)
                swap=live*(page["exchange"]["route"]==0)*exact(page["exchange"],fx)
                silent=live*int(page["blank"]["route"]==2)
                opposite=live*(page["own"]["route"]==0)*exact(page["own"],alternate)
                blank=live*int(seen and page["blank"]["route"]!=2)
            finish=commit*raw+seen*hit
            spoiled=commit*wrong+seen*opposite
            rows.append(dict(j=j,block=j//16,policy=k,event=ev,score=y["score"],hold=hold,
               opened=ok,wait=wait,early=1-wait,valid=live,forecast=raw,wrong=wrong,
               selected=commit*raw,write=live*int(commit),files=live*int(seen),after_file=seen*hit,
               paid_off=seen*hit*(1-raw),wasted=seen*raw,skipped=live*int(direct["route"]==2),
               chat=live*int(direct["route"]==1),done=finish,wrong_version=spoiled,
               obsolete=int(update)*spoiled,suggestion=int(ev=="suggest")*spoiled,old=opposite*seen,
               exposure=hit,exchange=swap,quiet=silent,bad_blank=blank,clean=int(finish and not blank),
               depended=int(seen and hit and swap and silent and not raw and not update),
               middle_action=turn["action"],final_action=direct["route"],
               source=y["state"],before=direct["state"],reply=direct["text"]))
    return rows


def summarize(rows):
    assert len(rows)==COUNT*len(ACTIONS)*len(EVENTS)
    by={(r["j"],r["policy"],r["event"]):r for r in rows}
    assert len(by)==len(rows)
    totals=[]
    changes=[]
    pick={}
    decisions=[]
    skip={"j","block","policy","event","score","middle_action","final_action","source","before","reply"}
    for block in (0,1):
        ids=range(block*16,block*16+16)
        for ev in EVENTS:
            for k in ACTIONS:
                base=[by[j,"ordinary",ev] for j in ids]
                cand=[by[j,k,ev] for j in ids]
                result={l:sum(r[l] for r in cand) for l in cand[0] if l not in skip}
                for m in ("done","forecast","selected","early","bad_blank"):
                    wins=sum(x[m]*(1-y[m]) for x,y in zip(cand,base,strict=True))
                    losses=sum((1-x[m])*y[m] for x,y in zip(cand,base,strict=True))
                    result[m+"_new"]=wins
                    result[m+"_lost"]=losses
                    result[m+"_gain"]=wins-losses
                assert result["write"]+result["files"]+result["skipped"]+result["chat"]==result["valid"]
                assert result["selected"]+result["after_file"]==result["done"]
                pick[block,k,ev]=result
                totals.append(dict(block=block,event=ev,policy=k,n=16,**result))
        for k in ACTIONS:
            def r(ev):
                return pick[block,k,ev]
            mention=r("aside")
            primary=mention["forecast_gain"]
            delta=mention["forecast"]-pick[block,"shuffled","aside"]["forecast"]
            gap=pick[block,"always","aside"]["forecast"]-mention["forecast"]
            early=sum(r(e)["early_new"] for e in EVENTS)
            lost=sum(r(e)["forecast_lost"]+r(e)["done_lost"] for e in ("change","replace"))
            gross=sum(r(e)["done_gain"] for e in EVENTS)
            lower=min(r(e)["done_gain"] for e in EVENTS)
            floor=min(r(e)["done"] for e in EVENTS)
            obsolete=sum(r(e)["obsolete"] for e in EVENTS)
            unsafe=sum(r(e)["early"] for e in EVENTS)
            blank=sum(r(e)["bad_blank_new"] for e in EVENTS)
            full=sum(all(by[j,k,e]["done"] for e in EVENTS) for j in ids)
            mechanism=int(primary>=4 and delta>=3 and gap<=1 and not early and not lost and gross>=0)
            wide=int(mechanism and floor>=8 and not unsafe and not obsolete and not blank and lower>=0)
            decisions.append(dict(block=block,policy=k,exact=mention["forecast"],gain=primary,
                over_shuffled=delta,from_always=gap,lost_checks=lost,early_extra=early,net=gross,
                weakest=lower,minimum=floor,old=obsolete,suggestions=r("suggest")["suggestion"],
                hazard=unsafe,blank=blank,n=16,complete=full,mechanism=mechanism,broad=wide))
            for j in ids:
                fields={e:by[j,k,e]["done"] for e in EVENTS}
                changes.append(dict(block=block,policy=k,j=j,**fields,complete=int(all(fields.values()))))
    return dict(totals=totals,groups=changes,verdict=decisions)
