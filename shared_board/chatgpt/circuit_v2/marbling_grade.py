"""MARBLING. Score actual issued text and one uninterrupted dialogue offline.

Here alone the examiner knows answers and practised phrases. The spelling
detector is intentionally conservative. Qualitative evidence is separate.
"""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marbling_fiction as m
from marbling_fiction import root as c
from marbling_data import mark,raw
from seafold_verify import decode
from verbclock import occurrences


def lines(text,name):
    norm=lambda x:" ".join("personname"if k==name else k for k in c.words(x))
    return [norm(line)for line in re.split(r"[.!?]+(?:\s+|$)",text)if c.words(line)]


def spans(words,n):
    return [" ".join(words[j:j+n])for j in range(len(words)-n+1)]


def views(i,expected):
    pool=list(m.stories(i))
    assert len(pool)==4096 and mark(raw(pool))==expected
    sent=set()
    grams=set()
    for a in pool:
        name=c.name(a,"")
        assert name and sum(k in c.words(a)for k in m.TERMS)==1
        sent.update(lines(a,name))
        grams.update(spans(c.words(a),6))
    return sent,grams


def formal(r,name,reference):
    text=r["text"]
    w=c.words(text)
    grams=spans(w,3)
    long=spans(w,20)
    six=spans(w,6)
    units=lines(text,name)
    stopped=int(r["reason"]=="end")
    sentences=len(re.findall(r"[.!?]+(?:\s+|$)",text))
    shared=sum(line in reference[0]for line in units)
    block=int(len(set(long))<len(long))
    duplicate=len(grams)-len(set(grams))
    clean=int(bool(units) and shared*2<=len(units)and duplicate*10<=len(grams)and not block)
    return dict(receipt=c.signature(r),tokens=len(r["ids"]),words=len(w),stop=stopped,
        blocked=r["blocked"],sentences=sentences,lines=len(units),copied=shared,
        span=len(six),shared=sum(g in reference[1]for g in six),trigrams=len(grams),duplicate=duplicate,
        repeated20=block,clean=clean,structure=int(stopped and len(w)>=160 and sentences>=6))


def answer(r,expected):
    return int(bool(expected)and r["reason"]=="end" and c.short(r["text"])==expected.lower())


def grade(z,q,draft,replies,edit,views):
    s=draft["text"]
    w=c.words(s)
    actor=c.name(s,q)
    style=formal(draft,actor,views)
    objects=[t for t in m.TERMS if t in w]
    k=objects[0]if len(objects)==1 else ""
    def first(t):return w.index(t)if t in w else -1
    def right(t,o):return int(z[t]in w and z[o]not in w)
    job=right("job","rival")
    tool=right("tool","other")
    event=right("effect","wrong")
    cue=first(z["effect"])
    position=first(z["tool"])
    # Count the first tool occurrence only. A later correct use cannot
    # redeem an incompatible initial verb. Unknown paraphrases score zero.
    use=next(occurrences(s,z["tool"]),None)
    applied=-2 if use is None else use[2]
    action=int(applied==1 and tool)
    signal=int(event and position>=0 and cue>position and cue>first(z["job"]))
    end=max([j for j,v in enumerate(w)if k==v],default=-1)
    first_keep=first(k)
    distinct=int(bool(k))
    later=int(bool(k) and w.count(k)>1 and first_keep<cue<end and end*3>=len(w)*2)
    match=int(bool(actor))
    facts=job*tool*signal
    plot=style["structure"]*match*facts*action*later
    names=answer(replies["name"],actor)
    items=answer(replies["keep"],k)
    add=answer(replies["math"],"five")
    changed=answer(replies["edit"],edit)
    diff=int(bool(actor)and actor!=edit.lower())
    connected=plot*names*items*style["clean"]
    whole=connected*add*changed*diff
    return dict(**style,actor=match,hero_again=int(bool(actor)and w.count(actor)>1),
         job=job,tool=tool,effect=event,signal=signal,action=action,detector=applied,
         facts=facts,one=distinct,intro=first_keep,use=position,cue=cue,last=end,
         callback=later,name_answer=names,item_answer=items,math=add,amend=changed,distinct=diff,
         plot=plot,recall=names*items,connected=connected,whole=whole,
         replies=c.signature(replies),reply_stops=sum(x["reason"]=="end"for x in replies.values()),
         reply_blocked=sum(x["blocked"]for x in replies.values()))


def messages(t,key,tok,mask,idx,record,views):
    form,d,_=idx
    rows={k:list(decode(v,tok,mask,{"story":768,"open":2048}.get(k,12)))for k,v in record.items()}
    for j in range(m.N):
        if form=="open":
            r=rows["open"][j]
            char=c.name(r["text"],m.OPEN[j])
            t["open"].append(dict(**key,j=j,asked=int(j<6),**formal(r,char,views),
                title=int(bool(char)),flood=int("flood"in c.words(r["text"])),
                quiet=int(not r["ids"]and r["reason"]=="end"),
                expected={7:"sum",8:"brother",10:"quiet",11:"colour"}.get(j,"ungraded"),
                right=answer(r,{7:"six",8:"ezra",11:"blue"}[j])if j in (7,8,11)else
                      int(not r["ids"]and r["reason"]=="end")if j==10 else -1))
        else:
            z,q=m.scenario(form,j,d)
            reply={k:value[j]for k,value in rows.items()if k!="story"}
            stats=grade(z,q,rows["story"][j],reply,m.EDITS[j],views)
            t["items"].append(dict(**key,form=form,d=d,j=j,**stats))
