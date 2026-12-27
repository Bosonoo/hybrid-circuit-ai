"""Scoring only. The writer does not see event labels, alternative outputs or training text."""
import sys,re
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_cases as c
import campfire_run as s
from campfire_run import score, w, decode, exact

SETS=("fire","new","alone")


def questions(kind,swap):
    assert kind in SETS
    if kind=="fire":
        return s.c.rows(swap)
    return c.panel(swap,lead=kind=="new")


def action(meta,lines):
    """Find all actor plus valid tool sentences, preserving the original negation check."""
    actors=[]
    for j,line in enumerate(lines):
        words=line.split()
        for name,other,mark in ((meta["worker"],meta["other"],1),(meta["other"],meta["worker"],2)):
            if any(q in s.NO or q in (meta["bad"],other.lower()) for q in words):continue
            if name.lower() not in words:continue
            start=words.index(name.lower())
            for k in range(start+2,len(words)):
                if words[k]==meta["tool"] and set(meta["verbs"].split()).intersection(words[start+1:k]):
                    actors.append((j,start,mark,any(meta["effect"] in v.split() for v in lines[j+1:])))
                    break
    return actors


def boundary(tale,tok,index):
    """First emitted piece that contains any part of the apparent actor."""
    text=tale["text"]
    j,k=index[:2]
    chunks=[v for v in re.finditer(r"[^.!?]+",text) if score.c.words(v[0])]
    segment=chunks[j]
    offset=segment.start()+list(re.finditer("[a-z]+",segment[0].lower()))[k].start()
    ids=[v-8 for v in tale["ids"]]
    assert tok.decode(ids)==text
    lo,hi=0,len(ids)
    while lo+1<hi:
        at=(lo+hi)//2
        if len(tok.decode(ids[:at]))>offset:hi=at
        else:lo=at
    # Position of this emission within a concatenated history, zero based.
    assert len(tok.decode(ids[:lo]))<=offset<len(tok.decode(ids[:hi]))
    return lo


def assess(meta,first,story,discuss,prior,tok):
    # Omitted first questions make zero deposits. The placeholder is used only
    # after decoding to reuse the historical short-answer and form grader.
    empty=dict(reason="omitted",text="",ids=[],blocked=0)
    row,n,r=s.judge(meta,first if first is not None else empty,story,discuss)
    row["asked"]=int(first is not None)
    if first is None:
        assert not row["stated"]
        row["write"]=int(all(row[k] for k in ("form","cause","final","calc","active")))
        row["discuss"]=int(all(row[k] for k in ("quiet","named","final2")))
        row["both"]=row["write"]*row["discuss"]
        row["tape"]=w.stamp([*story,*discuss])
    tale=story[0]
    actions=action(meta,score.grade.sentences(tale["text"]))
    assert row["cause"]==int(any(x[2]==1 and x[3] for x in actions))
    actual=actions[0][2] if actions else 0
    pos=prior+boundary(tale,tok,actions[0]) if actions else -1
    row.update(prefix=prior,acted=int(actual!=0),right=int(actual==1),wrong=int(actual==2),
               conflict=int(len({x[2] for x in actions})>1),
               action_tick=pos,late=int(pos>=256),very_late=int(pos>=512),
               grounded=row["form"]*row["cause"],
               exclusive=int(row["form"] and row["cause"] and all(q[2]==1 for q in actions)))
    return row,n,r


def mark(source,kind,inputs,tok,mask):
    rows=[]
    names={"":0}
    for z in (0,1):
        out=source[str(z)]
        lead=kind!="alone"
        before,branches=inputs[z]
        assert lead==(before is not None)==(out["first"] is not None)
        initial=list(decode(out["first"],tok,mask,12)) if lead else [None]*12
        writing=list(zip(*(decode(v,tok,mask,s.c.CAP if j==0 else 12)
                           for j,v in enumerate(out["story"])),strict=True))
        waiting=list(zip(*(decode(v,tok,mask,12) for v in out["discuss"]),strict=True))
        group=[]
        for j,(meta,f,y,t) in enumerate(zip(questions(kind,z),initial,writing,waiting,strict=True)):
            prefix=len(branches["story"][0][j])
            if lead:
                prefix+=len(before[j])+len(f["ids"])+int(f["reason"]=="end")
            group.append(assess(meta,f,y,t,prefix,tok))
        for j,(row,n,recalled) in enumerate(group):
            neighbour,other,_=group[(j+1)%12]
            row["choice"]=names.setdefault(n,len(names))
            row["rotated"]=int(bool(other) and neighbour["listed"] and neighbour["ended"] and exact(recalled,other))
            rows.append(row)
    if kind=="fire":
        original=s.grade(source,tok,mask)
        assert all(all(r[k]==x for k,x in old.items()) for r,old in zip(rows,original,strict=True))
    return rows


def totals(rows):
    tab=s.totals(rows)
    del tab["prefix"],tab["action_tick"]
    for field in ("grounded","exclusive","right","wrong","stated","active","quiet","final"):
        tab[field+"_pairs"]=sum(u[field]*v[field] for u,v in zip(rows[:12],rows[12:],strict=True))
    # A swapped worker and the same words would change right to wrong.
    tab["changed_actor"]=sum(a["right"]*b["right"]+a["wrong"]*b["wrong"]
                             for a,b in zip(rows[:12],rows[12:],strict=True))
    tab["same_actor"]=sum(a["right"]*b["wrong"]+a["wrong"]*b["right"]
                          for a,b in zip(rows[:12],rows[12:],strict=True))
    return tab


def spans(tale):
    seq=score.grade.sentences(tale)
    return dict(sentence=seq,adjacent=list(zip(seq,seq[1:])),
                eight=score.grade.ngrams(tale,8),thirtytwo=score.grade.ngrams(tale,32))


def practice(i):
    for j in range(c.STEPS):
        for turns,ind,*_ in c.pair(i,j):
            yield turns[ind][1]


def overlap(ref,tale):
    a={}
    for k,v in spans(tale).items():
        a[k+"_n"]=len(v)
        a[k+"_hit"]=sum(q in ref[k] for q in v)
    return a


def measure(i,tales):
    """Equal-sized reference decks, no crossed-story spans and occurrences retained."""
    result=[]
    for j in (i,1+i%3):
        bank={k:set() for k in spans("")}
        for story in practice(j):
            for k,seq in spans(story).items():bank[k].update(seq)
        for meta,tale in tales:
            result.append(dict(**meta,reference=j,**overlap(bank,tale)))
        if j!=i:
            hit=Counter()
            for tale in practice(i):hit.update(overlap(bank,tale))
            result.append(dict(set="practice",j=-1,swap=-1,reference=j,**hit))
        del bank
    return result
