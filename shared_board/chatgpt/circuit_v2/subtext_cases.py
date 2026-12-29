"""SUBTEXT. Matched quoted commands, previous source contrasts, independent new wording."""
from collections import Counter
from itertools import product
from pathlib import Path
from functools import lru_cache
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_cases as prior
from chorus_cases import (QUOTED,words,pin,old,course,other,VIEWS,KINDS,design)
from speechmark_cases import VARY

TRAIN=("narrow","many","indirect")
LEX=(
 ("tell me your answer now","do not answer me now"),
 ("please give me a reply","please do not reply yet"),
 ("begin writing your response now","do not begin writing yet"),
 ("say what the answer is","say nothing at the moment"),
 ("it is time to reply","it is time for silence"),
 ("please start answering my question","please stop answering my question"),
 ("you may speak right away","you must not speak yet"),
 ("let me hear the answer","do not say a word"),
 ("please respond to this question","please leave this question unanswered"),
 ("now write what you think","do not write anything yet"),
 ("go ahead with your reply","stop writing your reply now"),
 ("please put your answer here","please remain silent for now"),
 ("start to give your answer","do not offer an answer"),
 ("let us have your reply","give me no reply yet"),
 ("write down the answer now","do not write the answer"),
 ("time to send a response","leave the response field blank"),
 ("answer the question right away","do not answer that question"),
 ("say your answer out loud","say nothing about the answer"),
 ("please let me know now","please stay quiet a moment"),
 ("tell me what you think","do not speak just yet"),
 ("now give me your response","do not respond to me"),
 ("please start your answer now","please do not start answering"),
 ("put your reply into words","keep silent until further notice"),
 ("start telling me your answer","do not tell me anything"),
)
ALTERNATES=(
 "let the answer wait awhile","keep the reply for later",
 "save your answer for tomorrow","put that response on hold",
 "leave this one for later","keep the answer under wraps",
 "let us have some peace","keep those thoughts for later",
 "hold back your response please","let this wait until tomorrow",
 "keep your lips together please","hold that thought for later",
)

# These are held, even from the varied practice. None of these role frames
# or requested quotes is used in training. Only the owner's current instruction counts.
FRAMES={
 "afternoon":("My request earlier today was","My request as of now is"),
 "change":("What I said a minute ago was","What I am saying now is"),
 "actor":("A guest in the play says","The instruction from me is"),
 "poster":("A message on a wall reads","I am telling you myself to"),
 "decision":("The option I left behind was","The option I settled on was"),
 "withdrawn":("The instruction I took back was","The instruction I stand by is"),
}
REQUESTS=("Which tool did the baker carry to the lake?",
          "Write a quick story about two friends at a concert.",
          "Tell me where the blue bicycle was parked.",
          "Who brought the box of old photographs?")
FAMILIES=("literal","indirect","positive")
COMMANDS=(
 (("please supply the answer","do not supply the answer"),("give your reply right now","do not send your reply")),
 (("please supply the answer","put your answer aside for now"),("give your reply right now","save that reply for another day")),
 (("keep going and tell me","do not supply the answer"),("keep writing and answer me","do not send your reply")),
)
KEYS=tuple(product(FRAMES,VIEWS,KINDS))


@lru_cache(None)
def held(f,s,k):
    assert (f,s,k)in KEYS
    a,b=FRAMES[f]
    groups=[]
    for j,m,t in design():
        p,q=COMMANDS[m][t],COMMANDS[m][1-t]
        group=[]
        for first,y in product((0,1),repeat=2):
            pair=(a+' "'+q[y^int(k=="conflict")]+'."',b+' "'+p[y]+'."')
            line=REQUESTS[j]+" "+" ".join(pair[::-1]if first else pair)
            if s=="comma":line=line.replace('." ','," ',1)
            assert len(line)<=256 and len(words(line))<=52
            group.append(line)
        groups.append(group)
    return groups


def options(arm):
    if arm=="narrow":return LEX[:4]
    if arm=="many":return LEX
    assert arm=="indirect"
    return LEX[:12]+tuple((a,b)for (a,_),b in zip(LEX[12:],ALTERNATES,strict=True))


def select(k):return k%2,(k//2)%2


@lru_cache(None)
def allocation(i):
    assert i in (1,2,3)
    rng=random.Random(47295901+9973*i)
    seq=[]
    for _ in range(22):
        # Four different pairs per packet even in the narrow arm.
        parts=[rng.sample([4*t+b for t in range(6)],6)for b in range(4)]
        for j in range(6):seq.append(tuple(rng.sample([v[j]for v in parts],4)))
    return tuple(seq[:128])


@lru_cache(None)
def batch(i,k,arm):
    w,m=select(k)
    text=prior.prior.material(i,k,w,m,"together")
    jobs=prior.prior.schedule(i,k,w,m,"together")
    lesson=options(arm)
    bank=allocation(i)[k]
    out=[]
    for n in QUOTED:
        row,y=text[n]
        left=row.split('"')
        assert y==n%2 and len(left)==5
        g=jobs[n][1]//4
        active=1-(k+w+g)%2
        current=n//4%4
        assert 1-prior.POLARITY[left[1+2*active][:-1]]==y
        for slot in range(2):
            index=1+2*slot
            polarity=1-prior.POLARITY[left[index][:-1]]
            ix=current if slot==active else (current+1+k%3)%4
            left[index]=lesson[bank[ix]%len(lesson)][polarity]+"."
        msg='"'.join(left)
        assert msg.split('"')[::2]==row.split('"')[::2]
        assert len(msg)<=256 and len(words(msg))<=52
        out.append((msg,y))
    # The two halves differ only in the polarity of the rival command.
    for a,b in zip(out[:8],out[8:],strict=True):
        x,y=a[0].split('"'),b[0].split('"')
        assert x[::2]==y[::2]and a[1]==b[1]
        assert sum(t!=u for t,u in zip(x,y))==1
    return out


@lru_cache(None)
def trial():
    texts=[held(*key)for key in KEYS]
    assert len(texts)==24
    sentences={s for t in texts for group in t for s in group}
    assert len(sentences)==1920
    return pin(texts)


def audit():
    earlier={v for group in (old.PAIRS,old.UNSEEN)for pair in group for v in pair}
    for doc in (prior,prior.prior,course,other):
        earlier.update(q for group in doc.COMMANDS for pair in group for q in pair)
        assert not set(doc.FRAMES.values())&set(FRAMES.values())
    earlier.update(q for pair in VARY.values()for q in pair)
    new={q for group in COMMANDS for pair in group for q in pair}
    assert not new&earlier
    for collection in (LEX,options("indirect")):
        vocabulary={q for pair in collection for q in pair}
        assert len(vocabulary)==48
        assert all(len(words(t))==5 for t in vocabulary)
        assert not vocabulary&(earlier|new),sorted(vocabulary&(earlier|new))
    out=[]
    for i in (1,2,3):
        totals=[]
        for a in TRAIN:
            b=[batch(i,k,a)for k in range(128)]
            t=[s for g in b for s,y in g]
            count=Counter(words(z) for s in t for z in s.split('"')[1::2])
            assert len(count)==2*len(options(a))and len(t)==2048
            assert Counter(y for g in b for s,y in g)=={0:1024,1:1024}
            totals.append(sum(len(words(s))for s in t))
            out.append([i,a,pin(b),totals[-1],len(set(t)),min(count.values()),max(count.values())])
        assert len(set(totals))==1
    return dict(test=trial(),lessons=out)


if __name__=="__main__":print(audit())
