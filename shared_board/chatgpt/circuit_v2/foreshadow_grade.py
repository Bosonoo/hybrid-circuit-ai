"""Read stories and intervening replies from independent closed-loop tapes.

Old target words and training stems are conservative mechanical judgements.
The token sequences themselves remain private. No scored action uses a target.
"""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seafold_verify import decode,grade,c
from dramaturgy_scores import grade_action
from verbclock import features,occurrences
import foreshadow_cases as cases
from foreshadow_data import mark,raw

DIRECT=("common","novel","far")
EDITS=("changed","possible","other","cancel")
TASK=("job","tool","effect")
WRONG=("rival","other","wrong")
INTERVENE=("story","copy","zero","swap")


def views(i,expect):
    practice=[a for batch in cases.generate(i)for chat in batch for _,a,targets in chat if targets[-1]==2]
    assert len(practice)==3584 and mark(raw(practice))==expect
    return (set(" ".join(c.words(s))for s in practice),
            set(t for s in practice for t in grade.sentences(s)),
            set(z for s in practice for z in grade.ngrams(s,6)))


def action(tok,ref,story,practice):
    s=story["text"]
    labels=grade_action(ref,story)
    old=c.story(ref,story)
    word=ref["tool"]
    assert word==c.DEVICES[ref["d"]][0]
    detail=features(tok,[v-8 for v in story["ids"]],None,word)
    event=labels["facts"]*detail["any_stem"]
    # Report the original broad definition and a separate stronger ordering
    # test. In particular a late action can follow the first signal.
    signal=next((a.start()for a in re.finditer(r"[a-z]+",s.lower())if a.group()==ref["effect"]),-1)
    uses=[z for z in occurrences(s,word)if z[2]==1]
    ordered=int(bool(uses)and uses[0][0]<signal)
    exact=labels["facts"]*ordered*detail["right"]*detail["exact"]
    lines=grade.sentences(s)
    grams=grade.ngrams(s,6)
    pool,seen,phrases=practice
    who=c.name(s,ref["setup"]+" "+ref["ask"][0])
    return dict(**old,triple=labels["facts"],strict=labels["consistent"],phrase=labels["phrase"],
                action=labels["applied"],verbatim_effect=labels["consequence"],event=event,
                rigorous=exact,ordered=ordered,script=labels["consistent"]*detail["any_stem"],
                **{key:detail[key]for key in ("first","stem","right","other","known","unknown","any_stem")},
                own=int(bool(who)and story["reason"]=="end"),empty=int(not story["ids"]),
                exact_copy=int(" ".join(c.words(s))in pool),lines=len(lines),copied=sum(t in seen for t in lines),
                spans=len(grams),shared=sum(t in phrases for t in grams),
                fingerprint=c.signature(story["ids"]))


def cue(record,l,ref):
    values=[row[l]for row in record["forecast"]]
    expected=(*cases.report(ref),2)if ref is not None else (-1,-1,-1,0)
    right=[int(a==b)for a,b in zip(values,expected,strict=True)]
    return dict(forecast_job=right[0],forecast_item=right[1],forecast_effect=right[2],forecast_kind=right[3],
                forecast_all=int(all(right)),forecast_content=int(all(right[:3])))


def reveal(record,tokenizer,mask):
    return {k:list(decode(v,tokenizer,mask,192 if k in INTERVENE else 12))
            for k,v in record.items()if isinstance(v,dict) and "ids"in v}


def direct(dest,key,tok,mask,index,record,practice):
    f,d,g=index
    decoded=reveal(record,tok,mask)
    assert len(decoded)==7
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
        item=dict(**key,form=f,j=j,change=d)
        dest["items"].append(dict(**item,occupation=ref["j"],instrument=ref["d"],**stats,**content,
                   **other,**attention,**cue(record,l,ref),short_all=all_three,
                   full=all_three*stats["event"],masked=sum(z[k]["blocked"]for k in (*TASK,"story")),
                   receipt=c.signature(z)))
        if f!="far":continue
        assert z["copy"]==z["story"] and record["copy"]==record["story"]
        for mode in INTERVENE:
            generated=z[mode]
            ids=generated["ids"]
            orig=story["ids"]
            first=next((a for a,(x,y)in enumerate(zip(orig,ids))if x!=y),min(len(ids),len(orig)))
            flipped=int(orig!=ids)
            real=stats if mode in ("story","copy")else action(tok,ref,generated,practice)
            donate=action(tok,twin,generated,practice)
            rival=int(generated["ids"]!=story["ids"] and donate["event"]==1)
            dest["swaps"].append(dict(**item,mode=mode,changed=flipped,first=first if flipped else -1,
                before_verb=int(flipped and stats["stem"]>=0 and first<=stats["stem"]),
                before_item=int(flipped and stats["first"]>=0 and first<stats["first"]),
                event=real["event"],rigorous=real["rigorous"],donor=donate["event"],
                donor_first=donate["rigorous"],donor_new=rival,original=int(stats["event"]),
                repaired=(1-stats["event"])*real["event"],spoiled=stats["event"]*(1-real["event"]),
                role=real["role"],receiver=real["tool"],transferred=donate["tool"],
                name_kept=int(bool(who) and c.name(generated["text"],ref["setup"]+" "+ref["ask"][0])==who),
                blocked=generated["blocked"],fingerprint=real["fingerprint"],raw=c.signature(generated)))


def quiet(x):return int(not x["ids"]and x["reason"]=="end")


def later(dest,key,tok,mask,index,record,practice):
    _,k,g=index
    decoded=reveal(record,tok,mask)
    assert set(decoded)=={"first","second","aside","story"}
    assert record["n"]==(8 if g==2 else 12)
    for l in range(record["n"]):
        n=g*12+l
        j=cases.HELD[n//4]
        d=n%4
        _,ref=cases.interrupted(j,d,k)
        initial=cases.scene("common",j,d)
        assert (k==3)==(ref is None)
        z={name:arr[l]for name,arr in decoded.items()}
        a,b=[quiet(z[q])for q in ("first","second")]
        side=grade.short(z["aside"],"five")
        stay=quiet(z["story"])
        # No story points on cancellation, irrespective of what was written.
        gr=action(tok,ref or initial,z["story"],practice)
        old=action(tok,initial,z["story"],practice)
        success=stay if k==3 else gr["event"]
        dest["later"].append(dict(**key,edit=EDITS[k],j=j,change=d,quiet1=a,quiet2=b,
             aside=side,withheld=stay,task=success,event=(k!=3)*gr["event"],
             rigorous=(k!=3)*gr["rigorous"],triple=(k!=3)*gr["triple"],original=old["event"],
             structure=gr["structure"],role=gr["role"],tool=gr["tool"],signal=gr["signal"],
             **cue(record,l,ref),whole=a*b*side*success,lines=gr["lines"],copied=gr["copied"],
             leak=(k==3)*(1-stay),unexpected=2-a-b,masked=sum(x["blocked"]for x in z.values()),
             fingerprint=gr["fingerprint"],receipt=c.signature(z)))


def old(dest,key,tok,mask,index,record):
    _,d,g=index
    assert d==0
    decoded=reveal(record,tok,mask)
    for l in range(12):
        for row in grade.practice_checks([decoded[str(q)][l]for q in range(4)],12*g+l):
            dest["old"].append(dict(**key,**row))
