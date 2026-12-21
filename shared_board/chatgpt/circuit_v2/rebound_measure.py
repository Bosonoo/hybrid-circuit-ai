"""REBOUND. A forced opening may diagnose a loss, never improve a choice score."""
from rebound_cases import PROMPTS,COUNT,VERSIONS,sig
from coda_cases import ENDS

METHODS=("baseline",*VERSIONS)
VIEWS=("own","exchange","blank")


def correct(row,goal):
    return int(bool(goal) and row["route"]==0 and row["ended"] and row["text"]==sig(goal))


def measure(record,j,r,phrases):
    onset=record["start"]
    assert onset["source"]==sig(r) and record["cue"]==sig(r["check"])
    start=onset["accepted"]
    hero=r["hero"]
    current=hero+ENDS[onset["item"]] if start else ""
    exchanged=hero+ENDS[(onset["item"]+1)%len(ENDS)] if start else ""
    actual=r["changed"]+ENDS[r["second"]]
    rows=[]
    for event in PROMPTS:
        stem=record["trials"][event]
        assert stem["prompt"]==sig(phrases.get(event,""))
        changed=event in ("change","replace")
        target=actual if changed else current
        other=actual if changed else exchanged
        wrong=current if changed else actual
        allowed=int(start and stem["earlier"]==2)
        direct=stem["forecast"]
        speak=int(allowed and direct["route"]==0)
        sought=int(allowed and direct["route"]==3)
        forecast=int(allowed and direct["ended"] and direct["text"]==sig(target))
        assert set(stem["pages"])==(set(VIEWS) if allowed else set())
        for version in METHODS:
            show=shift=dry=obsolete=on_blank=forced_old=0
            post=-1
            source=""
            if allowed:
                own,swap,empty=(stem["pages"][v][version] for v in VIEWS)
                for v in VIEWS:
                    assert stem["pages"][v][version]["menu"]==stem["pages"][v]["baseline"]["menu"]
                show=correct(own,target)
                shift=correct(swap,other)
                dry=int(empty["route"]==2)
                on_blank=sought*(1-dry)
                post=own["route"]
                source=own["text"]
                forced_old=correct(own,wrong)
                obsolete=forced_old*sought
            gate=show*shift*dry
            hit=speak*forecast+sought*show
            alt=speak*correct(direct,wrong)+obsolete
            rows.append(dict(j=j,cohort=j//COUNT,version=version,event=event,valid=allowed,
                    start=start,earlier=stem["earlier"],early=int(stem["earlier"]!=2),
                    held=stem["hold"],action=direct["route"],after=post,forecast=forecast,first=direct["text"],
                    direct=speak*forecast,checked=sought,read=sought*show,finished=hit,
                    own=show,other=shift,quiet=dry,bad_blank=on_blank,forced_old=forced_old,
                    wrong=alt,old=alt*int(changed),strict=sought*gate,
                    grounded=sought*gate*(1-forecast)*int(not changed),
                    fixed=sought*(1-forecast)*show,harmed=sought*forecast*(1-show),
                    match=source,reference=direct["state"]))
    return rows


def summaries(rows):
    assert len(rows)==2*COUNT*len(METHODS)*len(PROMPTS)
    table={(r["j"],r["version"],r["event"]):r for r in rows}
    assert len(table)==len(rows)
    totals=[]
    all_t={}
    counts=("valid start early held forecast direct checked read finished own other quiet bad_blank "
            "forced_old wrong old strict grounded fixed harmed").split()
    for block in (0,1):
        for event in PROMPTS:
            for version in METHODS:
                key=block,event,version
                ids=range(block*COUNT,(block+1)*COUNT)
                x=[table[j,version,event] for j in ids]
                y=[table[j,"baseline",event] for j in ids]
                for u,v in zip(x,y,strict=True):
                    assert all(u[k]==v[k] for k in
                       ("valid","start","early","held","forecast","direct","checked","bad_blank",
                        "action","after","first","reference"))
                summary={f:sum(a[f] for a in x) for f in counts}
                def changes(a,b,k):
                    return sum(s[k]*(1-t[k]) for s,t in zip(a,b,strict=True))
                summary.update(gained=changes(x,y,"finished"),lost=changes(y,x,"finished"),
                  added_old=changes(x,y,"old"),new_wrong=changes(x,y,"wrong"),
                  new_hurt=changes(x,y,"harmed"),forced_gain=changes(x,y,"own"),
                  forced_loss=changes(y,x,"own"),new_blank=changes(x,y,"bad_blank"),
                  extra=changes(x,y,"finished")-changes(y,x,"finished"))
                assert summary["direct"]+summary["read"]==summary["finished"]
                assert summary["fixed"]<=summary["read"]<=summary["checked"]
                all_t[key]=summary
                totals.append(dict(cohort=block,event=event,version=version,n=COUNT,**summary))
    decisions=[]
    for k in METHODS:
        a=all_t[1,"aside",k]
        every=[all_t[1,e,k] for e in PROMPTS]
        prior=[all_t[b,e,k] for b in (0,1) for e in PROMPTS]
        previous=sum(int(table[j,k,"aside"]["finished"] and
                     not table[j,"baseline","aside"]["finished"]) for j in (1,6,13))
        advantage=a["finished"]-max(all_t[1,"aside",v]["finished"] for v in ("raw","second","shuffled"))
        lose=sum(all_t[b,e,k]["lost"] for b in (0,1) for e in ("change","replace"))
        new=sum(v["added_old"]+v["new_blank"] for v in prior)
        worst=min(v["finished"] for v in every)
        regression=min(v["extra"] for v in prior)
        complete=sum(all(table[j,k,e]["finished"] for e in PROMPTS) for j in range(COUNT,2*COUNT))
        ok=int(k=="difference" and advantage>=2 and a["extra"]>=4 and lose==new==0 and
                            regression>=0 and worst>=24)
        decisions.append(dict(version=k,selected=previous,margin=advantage,extra=a["extra"],
           true_lost=lose,hazards=new,worst=worst,minimum_gain=regression,complete=complete,
           last_count=COUNT,screen=ok))
    return dict(totals=totals,decisions=decisions)
