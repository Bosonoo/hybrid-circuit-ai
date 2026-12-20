"""One change to ALMANAC, a more varied distribution of lessons."""
from collections import Counter
from itertools import permutations
import random
import re
from almanac_cases import (QUESTIONS,UNSEEN,VERBS,PAST,ING,SUBJECTS,TASKS,PERMS,LEARN,case,
                           PANEL,examples,story,sign,audit as check_old)

SALT=8256809
EXTRA=("newasks","four","both")
ALL=PANEL+EXTRA
PAD=("familiar","both")
# Each role gets the same number of possible surface forms.
VARIED=(
    ("Which did I mention before the others?","What is the first thing I described?",
     "Which action did I tell you about first?","In my words, what came first?",
     "Of those actions, what was named first?","Which action did you hear first?"),
    ("In reality, which action came first?","What happened to begin with?",
     "Which action took place before the others?","What occurred first in time?",
     "What was really first?","What did the animal actually do first?"),
    ("Which one immediately preceded the last action?","What did they do next to last?",
     "Name the one right before the last.","What happened just before the final action?",
     "Which was just before the end?","In time order, what's second from last?"),
    ("Please say what happened in order.","Tell me the real sequence of events.",
     "Put the events in time order for me.","Give me the actions from first to last.",
     "Tell me the sequence.","Say them as they happened."),
    ("Please play them on the pad in order.","Show what happened on the pad.",
     "Using the pad, play the actions from first to last.","Play what happened, in order.",
     "On the pad please play the sequence.","Play the events as they happened."),
    ("Please don't play anything. Say them in time order.","List all events. No playing.",
     "Keep off the pad and name them in order.","Just say what happened without playing.",
     "Only tell me the actions. Do not use the pad.","Don't play them on the pad. Tell me."))
FRESH=(
    ("Which one did I speak of first?","Which action was the first one you heard?"),
    ("What action happened first in real time?","What took place first in this account?"),
    ("What was the action before the very last one?","Which came right before the final event?"),
    ("Give me the whole sequence in order of time.","Describe the actions in chronological order."),
    ("Please play those events in order on the pad.","On the pad, show the sequence as it happened."),
    ("No pad this time. Tell me what happened in order.","Tell me the order but leave the pad alone."))


def phrase(who,row,late,bit,style):
    assert late in (0,1) and len(row)>=2+late
    if len(row)>=3 and style<4:
        if not late:
            return story(who,row,0,bit,style)
        prefix=story(who,row[:3],1,bit,style)
        return prefix if len(row)==3 else prefix[:-1]+", then "+PAST[row[3]]+"."
    verb="after" if bit else "before"
    lead="The "+SUBJECTS[who]
    if late:
        lead+=" "+PAST[row[0]]+". It"
    x,y=row[late:late+2]
    first=PAST[x]
    next_event=ING[y]
    clause=(f"{first} {verb} {next_event}",f"{first} {verb} it {PAST[y]}",
            f"{first} {verb} {next_event}",f"{first} {verb} it {PAST[y]}",
            f"{first} {verb} {next_event}",f"{first} {verb} it {PAST[y]}",
            f"{first} right {verb} {next_event}",f"{first} {verb} it {PAST[y]}",
            f"{first} {verb} {next_event}")[style]
    text=lead+" "+clause
    if len(row)>late+2:
        mid=(", then ",", then it ",". Next it ",". Then it ",", and then ",
             ". At last it ",", then it ",". Next, it ",", and later ")[style]
        if len(row)>late+3 and style==5:
            mid=". Next it "
        text+=mid+PAST[row[late+2]]
    if len(row)>late+3:
        text+=", then "+PAST[row[late+3]]
    return text+"."


def item(index,who,row,late,bit,style,questions,face,scene):
    # Use the old criterion on variable-length action lists.
    temp=row if len(row)>2 else (*row,0)
    ref=case(index,who,temp,0,bit,0,0,face,scene)
    actual=list(row)
    if bit:
        actual[late],actual[late+1]=actual[late+1],actual[late]
    return dict(ref,account=phrase(who,row,late,bit,style),mention=list(row),actual=actual,
           answers=([row[0]],actual[:1],actual[-2:-1],actual,actual,actual),
           offset=late,questions=questions)


def panel(k):
    if k in PANEL:
        return list(examples(k))
    assert k in EXTRA
    if k=="newasks":
        return [dict(d,questions=tuple(q[d["index"]//2%2] for q in FRESH)) for d in examples("familiar")]
    new=[]
    for j,triple in enumerate(PERMS):
        row=(*triple,max(x for x in range(6) if x not in triple))
        which=FRESH if k=="both" else QUESTIONS
        forms=tuple(r[j%len(r)] for r in which)
        for bit in (0,1):
            new.append(item(2*j+bit,j%6,row,0,bit,8 if k=="both" else 2,
                            forms,j%2,SALT+3000+j))
    return new


def course(seed):
    rng=random.Random(SALT+seed)
    # Neither the first three actions nor the shuffled first three may
    # duplicate one of the 24 reserved triples in the four-event lessons.
    triples=set(LEARN)
    def permitted(q,late):
        rev=list(q)
        rev[late],rev[late+1]=rev[late+1],rev[late]
        return tuple(q[:3]) in triples and tuple(rev[:3]) in triples
    by_offset={j:[q for q in permutations(range(6),4) if permitted(q,j)] for j in (0,1)}
    pairs=list(permutations(range(6),2))
    counts=Counter()
    sizes=[2,3,3,4]*192
    rng.shuffle(sizes)
    for j,n in enumerate(sizes):
        late=int(n>2 and rng.random()<.25)
        row={2:pairs,3:LEARN,4:by_offset[late]}[n]
        seq=row[counts[n]%len(row)] if n!=4 else rng.choice(row)
        counts[n]+=1
        who,face=rng.randrange(6),rng.randrange(2)
        question=tuple(rng.choice(a if rng.random()<.50 else b) for a,b in zip(QUESTIONS,VARIED,strict=True))
        style=rng.randrange(8)
        for bit in (0,1):
            yield item(2*j+bit,who,seq,late,bit,style,question,face,SALT+6000+j)


def norm(t):
    return " ".join(re.findall("[a-z]+",t.lower()))


def audit():
    data={k:panel(k) for k in ALL}
    controls={norm(q) for q in UNSEEN}|{norm(q) for group in FRESH for q in group}
    target={norm(d["account"]) for rows in data.values() for d in rows}
    orders={tuple(d["actual"]) for rows in data.values() for d in rows}
    assert len(controls)==18 and all(len(a)==48 for a in data.values())
    def check(rows):
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a["account"].replace(" before "," after ")==b["account"]
            assert a["questions"]==b["questions"] and a["face"]==b["face"]
            assert a["mention"]==b["mention"]==a["actual"]!=b["actual"]
            for d in (a,b):
                assert max(map(len,(*d["questions"],d["account"])))<=72,d["account"]
                assert d["answers"][2]==d["actual"][-2:-1]
                assert len(d["questions"])==len(TASKS) and d["permits"]==(0,0,0,0,1,0)
    for rows in data.values():
        check(rows)
    studies=[]
    for i in (1,2,3):
        rows=list(course(i))
        check(rows)
        assert Counter(len(r["actual"]) for r in rows)=={2:384,3:768,4:384}
        assert all(tuple(r["actual"]) not in orders for r in rows)
        assert all(norm(r["account"]) not in target and
                  not {norm(q) for q in r["questions"]}&controls for r in rows)
        studies.append(dict(seed=i,course=sign(rows),statements=len({d["account"] for d in rows}),
             questions=len({q for d in rows for q in d["questions"]}),answers=sum(len(r["actual"]) for r in rows)))
    return dict(before=sign(check_old()),held=sign(data),practice=studies,questions=len(controls))


if __name__=="__main__":
    doc=audit()
    print(sign(doc),doc)
