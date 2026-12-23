"""CHAPBOOK. Score actual issued text and one uninterrupted dialogue offline.

Here alone the examiner knows answers and practised phrases. The spelling
detector is intentionally conservative. Qualitative evidence is separate.
"""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_fiction as m
from chapbook_fiction import root as c
from chapbook_data import mark,raw
from seafold_verify import decode
NAMES=tuple(x.lower()for x in m.NAMES)
TOOLS=tuple(m.book.TOOLS)


def lines(text,name):
    norm=lambda x:" ".join("personname"if k in NAMES else k for k in c.words(x))
    return [norm(line)for line in re.split(r"[.!?]+(?:\s+|$)",text)if c.words(line)]


def spans(words,n):
    return [" ".join(words[j:j+n])for j in range(len(words)-n+1)]


def views(i,expected,extra):
    pool=list(m.stories(i))
    assert len(pool)==4096 and mark(raw(pool))==expected
    follow=[turns[0][1] for batch in m.generate(i)for turns,marks in batch[4:5]if turns[0][2][-1]==2]
    assert len(follow)==512 and mark(raw(follow))==extra
    pool.extend(follow)
    sent=set()
    grams=set()
    for a in pool:
        sent.update(lines(a,None))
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
    clean=int(bool(units) and shared*2<=len(units)and not block)
    return dict(receipt=c.signature(r),tokens=len(r["ids"]),words=len(w),stop=stopped,
        blocked=r["blocked"],sentences=sentences,lines=len(units),copied=shared,
        span=len(six),shared=sum(g in reference[1]for g in six),trigrams=len(grams),duplicate=duplicate,
        repeated20=block,clean=clean,structure=int(stopped and len(w)>=100 and sentences>=5))


def answer(r,expected):
    return int(bool(expected)and r["reason"]=="end" and c.short(r["text"])==expected.lower())


def grade(z,q,draft,replies,edit,views):
    s=draft["text"]
    w=c.words(s)
    actor=next((k for k in w if k in NAMES),"")
    device=next((k for k in w if k in TOOLS),"")
    style=formal(draft,actor,views)
    kinds=[k for k in m.TERMS if k in w]
    kept=kinds[0]if len(kinds)==1 else ""
    care=[n for n,word in enumerate(w)if word==kept]
    callback=int(len(care)>1 and 20*care[0]<7*len(w)and 20*care[-1]>=13*len(w))
    hero_ok=int(actor==z["hero"].lower())
    device_ok=int(device==z["tool"])
    tied=hero_ok*device_ok
    start=w.index(z["tool"])+1 if device_ok else len(w)
    later=int(any(k.startswith(z["effect"])for k in w[start:]))
    achieved=later*tied
    quality=achieved*style["structure"]*style["clean"]*callback
    asks=dict(name_answer=answer(replies["name"],actor),item_answer=answer(replies["keep"],kept),
               math=answer(replies["math"],"five"),amend=answer(replies["edit"],edit))
    whole=int(quality and all(asks.values()))
    return dict(**style,**asks,seen=int(z["j"]<10),
       expect=z["name"],required=z["index"],first=NAMES.index(actor)if actor else -1,
       device=TOOLS.index(device)if device else -1,item=m.TERMS.index(kept)if kept else -1,
       actor=hero_ok,tool=device_ok,pair=tied,observed=later,effect=achieved,distinct=int(bool(kept)),
       earliest=care[0]if care else -1,latest=care[-1]if care else -1,callback=callback,
       written=quality,whole=whole,reply_stops=sum(v["reason"]=="end"for v in replies.values()),
       reply_blocked=sum(v["blocked"]for v in replies.values()))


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
