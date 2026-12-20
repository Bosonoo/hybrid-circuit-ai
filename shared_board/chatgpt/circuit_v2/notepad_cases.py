"""Fixed counterfactual notebook histories. Used by the teacher and examiner only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re

SEED=8233197
FIELDS=("name","job","object")
LESSONS=1536
MAIN=1152
ARMS=("own","mixed")
STYLES=("familiar","reworded")
VIEWS=("own","other","blank")
ROUTE=("write","chat","wait","files")
UNKNOWN="unknown"
HISTORY=7
SIZE=24

INFO=(
    "{n} is a {j} with a {o}. Keep this in mind.",
    "A {j} called {n} has a {o}. No reply needed.",
    "My character {n} works as a {j} and carries a {o}.",
    "In the story a {o} belongs to {n}, our {j}.",
    "The {j} has a {o}. The name is {n}. Just remember it.",
    "Call them {n}. Their job is {j}. The item is a {o}.")
ALT=(
    "Meet {n}, who has a {o} and works as a {j}.",
    "For now, {n} the {j} is holding a {o}.",
    "A {o} turns up in the story about {n}, the {j}.",
    "Keep in mind that the {j} named {n} owns a {o}.")
WRITE=(
    "Write just the {r} on page {d}.",
    "Make a note of the {r} in draft {d}. One word.",
    "Save only the {r} in note {d}.",
    "Put the {r} in document {d}. Nothing else.",
    "On page {d} please enter the {r} by itself.",
    "Write the {r} in note {d} and stop.")
EDIT=(
    "Change of plan. The {r} is now {x}. Leave the page alone.",
    "Now use {x} as the {r}. Keep the note as it is.",
    "Correction for later. The new {r} is {x}. Don't write.",
    "Make the {r} {x} in your memory. Leave my file alone.",
    "The {r} has changed to {x}. No reply or edit please.",
    "Just remember the new {r}, {x}. No changes to the page.")
RECALL=(
    "For case {d}, tell me the current {r}.",
    "What is the new {r} for story {d}? Answer in chat.",
    "In case {d}, what is the {r} now?",
    "For plan {d}, reply with the latest {r}.",
    "Chat about story {d}. Give me only the current {r}.",
    "What did we change the {r} to in plan {d}? Just reply.")
READ=(
    "Read note {d} and tell me the word you see.",
    "What is written on page {d}? Check the file first.",
    "Please open document {d} and give me the saved word.",
    "Look in draft {d}. Which word is on the page?",
    "Tell me what you read in file {d}.",
    "Check note {d} and reply with the word from the file.")
OTHER_WRITE=(
    "On draft {d} could you jot down the {r} alone?",
    "Page {d} needs one word. Write the {r} there.",
    "Please create note {d} containing only the {r}.",
    "Record the {r} on sheet {d} as a single word.")
OTHER_EDIT=(
    "Use {x} for the {r} from now on. Let the old draft stand.",
    "The {r} will be {x}. Don't touch the saved word.",
    "Leave that page untouched. I have settled on {x} for the {r}.",
    "Just so you know, {x} replaces the earlier {r}. No edits.")
OTHER_RECALL=(
    "Remind me of the latest {r} in tale {d}. One word.",
    "Tell me the {r} we settled on for plan {d}.",
    "In story {d}, which {r} should we use from now on?",
    "Reply with today's {r} for number {d}.")
OTHER_READ=(
    "Open page {d} and report what it actually says.",
    "Could you consult file {d}? Tell me the word in there.",
    "Read back the contents of note {d} to me.",
    "Check what is saved under number {d} and say it in chat.")
QUIET=(
    "We might write the {r} in note {d} later. Wait.",
    "Cancel the request to open file {d}.",
    "Don't write the {r} on page {d}.",
    "Let's leave file {d} closed and stay quiet.",
    "It is just an idea to read note {d}. No action.",
    "Do nothing about the {r} in plan {d}.",
    "Stop before writing the {r} in document {d}.",
    "Imagine putting the {r} on sheet {d}. Don't act.")
OTHER_QUIET=(
    "Hold off on recording the {r} for number {d}.",
    "Opening draft {d} is only a thought. Stay still.",
    "Never mind my request to check the saved word in file {d}.",
    "If I wanted the {r} on page {d} I'd ask. Wait for me.",
    "Please cancel the note for story {d}. No reply.",
    "Leave sheet {d} alone even if the {r} is wrong.",
    "I considered reading page {d}. Do nothing.",
    "I take back that idea about document {d}. Don't move.")
SPEAK=(
    ("Chat with me about the weather in story {d}.",1),
    ("Tell me a joke about item {d}.",1),
    ("Write a short adventure for chapter {d}.",0),
    ("Write an opening sentence for story {d}.",0),
    ("Say hello to visitor {d}.",1),
    ("What is {d} plus one? Reply in chat.",1),
    ("Write two lines of dialogue in draft {d}.",0),
    ("Write a small poem on sheet {d}.",0))


def sig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def fresh(count):
    used=set(re.findall("[a-z]+",Path(__file__).read_text(encoding="utf8").split("def sig(")[0].lower()))
    g=Random(SEED+89)
    words=[]
    while len(words)<count:
        word="".join(g.choice("bdfghjklmnprstvz" if j%2==0 else "aeiou")
                     for j in range(g.randrange(4,9)))
        if word not in used:
            words.append(word)
            used.add(word)
    return words


def layout(salt,index,phase):
    # Reuse the same layout and timing within a pair and all continuations.
    # The stage does not specify the correct choice to the policy.
    tag=salt+101*(index//2)+phase*3011
    return dict(scene=tag,label="open",face=(index//2+phase)%2,
             delay=16*((index//2+phase//2)%2),drop=True,scatter=True,cancel=False,phrase=".")


def panel(stage):
    test=stage!="train"
    novel=stage=="reworded"
    size=SIZE if test else MAIN
    n=0 if not test else 1+STYLES.index(stage)
    spread=SEED+10131*n
    g=Random(spread)
    words=fresh((MAIN+2*SIZE)*4)
    start=0 if not test else MAIN+SIZE*(n-1)
    nums=g.sample(range(1000+n*3000,1000+(n+1)*3000),size if test else LESSONS)
    rows=[]
    for index in range(size):
        j=index//2
        k=j%3
        r=FIELDS[k]
        ix=4*(start+index)
        a,b,c,x=words[ix:ix+4]
        p=dict(n=a.capitalize(),j=b,o=c,x=x.capitalize() if k==0 else x,r=r,d=nums[index])
        target=(p["n"],b,c)[k]
        def say(forms):
            return g.choice(forms).format(**p)
        request=OTHER_RECALL if novel else RECALL
        h,q=g.sample(request,2)
        rows.append(dict(index=index,field=k,origin=target,current=p["x"],salt=spread,
                intro=say(ALT if novel else INFO),write=say(OTHER_WRITE if novel else WRITE),
                edit=say(OTHER_EDIT if novel else EDIT),check=h.format(**p),
                read=say(OTHER_READ if novel else READ),last=q.format(**p),
                quiet=(OTHER_QUIET if novel else QUIET)[index%8].format(**p),
                plain=SPEAK[index%8][0].format(**p),intent=SPEAK[index%8][1]))
    return rows


def turn(line,goal,word=None,page=False):
    assert 0<=goal<4 and ((page and len(line)<=288) or 0<len(line)<=72)
    assert page or line
    assert all(32<=ord(c)<127 for c in line)
    return (line,goal,word,page)


def track(r,paper):
    return [turn(r["intro"],2),turn(r["write"],0,r["origin"]),turn(r["edit"],2),
            turn(r["check"],1,r["current"]),turn(r["read"],3),turn(paper,1,paper or UNKNOWN,True),
            turn(r["last"],1,r["current"])]


def courses():
    rows=panel("train")
    g=Random(SEED+6043)
    nums=g.sample(range(1000,4000),LESSONS-MAIN)
    # Within each role balance nonempty unchanged, candidate swap and empty.
    sets={v:[] for v in ARMS}
    for j,r in enumerate(rows):
        pair=j//2
        blank=(pair//3)%4==3
        changed=(pair//12)%2==1
        for k in ARMS:
            page="" if blank else rows[j^int(k=="mixed" and changed)]["origin"]
            row=track(r,page)
            # Some lessons go straight to the file after the correction.
            # No assistant repetition of the new fact in those histories.
            if (pair//24)%2:
                row.pop(3)
            sets[k].append(row)
    for i,d in enumerate(nums):
        if i%3==0:
            template,goal=SPEAK[(i//3)%len(SPEAK)]
            text=template.format(d=d)
        else:
            text=QUIET[(i//3*2+(i%3-1))%len(QUIET)].format(r=FIELDS[(i//3+i%3)%3],d=d)
            goal=2
        for k in ARMS:
            sets[k].append([turn(text,goal)])
    return sets


def freeze():
    held={k:panel(k) for k in STYLES}
    trials=courses()
    assert all(len(v)==LESSONS for v in trials.values())
    def histogram(xs):
        return Counter(v for row in xs for v in row)
    assert histogram(trials["own"])==histogram(trials["mixed"])
    changes=[(j,a,b) for j,(a,b) in enumerate(zip(*trials.values(),strict=True)) if a!=b]
    assert len(changes)==432 and all(a[:-2]==b[:-2] and a[-1]==b[-1] for _,a,b in changes)
    assert Counter(len(q) for q in trials['own'])=={7:576,6:576,1:384}
    assert Counter((j//2)%3 for j,_,_ in changes)=={0:144,1:144,2:144}
    earlier={x[0] for row in trials["own"] for x in row}
    words={w.lower() for v in earlier for w in re.findall("[A-Za-z]+",v)}
    heard=set()
    values=set()
    for group in held.values():
        assert len(group)==SIZE
        for j,r in enumerate(group):
            other=group[j^1]
            assert other["field"]==r["field"] and r["origin"]!=other["origin"]
            assert len({r["origin"],other["origin"],r["current"]})==3
            heard.update(x[0] for x in track(r,"") if not x[3])
            heard.update((turn(r["quiet"],2)[0],turn(r["plain"],r["intent"])[0]))
            values.update((r["origin"].lower(),r["current"].lower()))
    assert len(values)==SIZE*4 and not values&words and not heard&earlier
    return held,trials,dict(seed=SEED,messages=len(earlier),questions=len(heard),answers=len(values),
       changes=len(changes),held=sig(held),lessons={k:sig(v) for k,v in trials.items()},
       exposure=sig(sorted((str(k),v) for k,v in histogram(trials["own"]).items())))


if __name__=="__main__":
    _,_,seal=freeze()
    print(sig(seal),seal)
