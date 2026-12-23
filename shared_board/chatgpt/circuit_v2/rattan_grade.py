"""RATTAN. Decode all free outputs. Keep alternate signals out of ordinary scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foreshadow_grade import action,c,cases,decode,grade,cue,TASK,WRONG

MODES=("sham","owner","transfer")


def initial(text):
    words=c.words(text)
    def hit(pool):return next((pool.index(x)for x in words if x in pool),-1)
    return (hit([a[0]for a in c.JOBS]),hit([a[0]for a in c.DEVICES]),hit([a[1]for a in c.DEVICES]))


def direct(dest,key,tok,mask,index,record,practice):
    f,d,g=index
    active=key["arm"]=="linked"
    decoded={k:list(decode(v,tok,mask,192 if k in ("story",*MODES)else 12))
              for k,v in record.items()if isinstance(v,dict)and "ids"in v}
    assert set(decoded)=={"story",*TASK}|(set()if f=="far"else {"instant","aside","delayed"})|(set(MODES)if active else set())
    for l in range(12):
        j=g*12+l
        z={k:arr[l]for k,arr in decoded.items()}
        ref=cases.scene(f,j,d)
        twin=cases.scene(f,j,d^1)
        story=z["story"]
        stats=action(tok,ref,story,practice)
        who=c.name(story["text"],ref["setup"]+" "+ref["ask"][0])
        credit=stats["own"]
        content={"answer_"+k:grade.short(z[k],ref[k])for k in TASK}
        all_three=int(all(content.values()))
        other={"alternative_"+k:grade.short(z[k],ref[v])for k,v in zip(TASK,WRONG,strict=True)}
        attention=dict(instant=-1,aside=-1,delayed=-1)
        if f!="far":
            attention.update(instant=credit*grade.short(z["instant"],who),
                        aside=grade.short(z["aside"],"five"),delayed=credit*grade.short(z["delayed"],who))
        first,tool,signal=initial(story["text"])
        item=dict(**key,form=f,j=j,change=d)
        dest["items"].append(dict(**item,first_job=first,first_tool=tool,first_signal=signal,occupation=ref["j"],instrument=ref["d"],**stats,**content,
                   **other,**attention,**cue(record,l,ref),short_all=all_three,
                   full=all_three*stats["event"],masked=sum(z[k]["blocked"]for k in (*TASK,"story")),
                   receipt=c.signature({k:v for k,v in z.items()if k not in MODES})))
        if not active:continue
        assert z["sham"]==z["story"] and ref["tool"]!=twin["tool"]
        for mode in MODES:
            v=z[mode]
            ids=v["ids"]
            orig=story["ids"]
            at=next((q for q,(x,y)in enumerate(zip(orig,ids))if x!=y),min(len(ids),len(orig)))
            change=int(orig!=ids)
            local=stats if mode=="sham"else action(tok,ref,v,practice)
            other_ref=cases.scene(f,j,d^2)if mode=="owner"else (twin if mode=="transfer"else ref)
            if mode=="owner":
                assert other_ref["job"]!=ref["job"] and other_ref["tool"]==ref["tool"]
            donor=action(tok,other_ref,v,practice)
            voice=initial(v["text"])
            dest["swaps"].append(dict(**item,mode=mode,job_now=voice[0],item_now=voice[1],signal_now=voice[2],changed=change,first=at if change else -1,
                before_verb=int(change and stats["stem"]>=0 and at<=stats["stem"]),
                before_item=int(change and stats["first"]>=0 and at<stats["first"]),
                event=local["event"],rigorous=local["rigorous"],donor=donor["event"],
                donor_first=donor["rigorous"],donor_new=change*donor["event"],original=stats["event"],
                repaired=(1-stats["event"])*local["event"],spoiled=stats["event"]*(1-local["event"]),
                role=local["role"],receiver=local["tool"],transferred=donor["tool"],
                name_kept=int(bool(who) and c.name(v["text"],ref["setup"]+" "+ref["ask"][0])==who),
                blocked=v["blocked"],fingerprint=local["fingerprint"],raw=c.signature(v)))
