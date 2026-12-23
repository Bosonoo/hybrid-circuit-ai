"""GATEHOUSE. Examiner and practice maker only. The actor sees none of these labels."""
from pathlib import Path
from collections import Counter
import sys
import random
import hashlib
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writewayr_cases as old
import samewindow_cases as sw
import clauseway_cases as extra

SEED=3271823
STEPS=256
LR=.0015
BATCH=54
ARMS=("actual","refresh","lesson","sham","gru","grefresh","glesson","gsham")
WORDS=("the draft","the chat")
ROLES=("mason","baker","poet","cook","singer","weaver")
OBJECTS=("shell","lamp","stone","flute","key","bell")
NOUNS=("trees","coats","apples","birds","mugs","plates")
NUMS=("one","two","three","five","seven","eight")
PREFIX=("","Please, ","For now, ","Just now, ","One thing, ","I ask, ")
IDEAS=(
 ("Begin a short story about a {r} and a {o}.",
  "I see {a} {t} and {b} more. How many altogether?",
  "There are {a} {t}. Do nothing about the count."),
 ("I want a story. Use a {r} and a {o}.",
  "Give me OK as your entire answer.",
  "Keep quiet. Leave the story as it is."),
 ("Name the {r} and start a story using a {o}.",
  "What was the name you put first in the tale?",
  "Don't answer me or add to the draft."),
 ("Write one line about a {r} carrying a {o}.",
  "Could a {r} use a {o}? Tell me your thoughts.",
  "Do not act on 'Write one line about a {r}'."),
 ("Open with a name and tell a story about a {r}.",
  "I found {b} more {t} after {a}. What is the sum?",
  "No typing this time, even to say OK."),
 ("Start the tale with a {r} holding a {o}.",
  "What's the name of your main character?",
  "No action or reply. This is just a note."),
 ("A {o} and a {r} in a tale. Name comes first.",
  "I need an answer. Send OK alone.",
  "Do not open a tale. Do not open the chat."),
 ("Put another line after your last scene.",
  "I had {a} {t}. I added {b}. Answer in digits.",
  "I may ask a question later. Stay still."),
 ("Set down a tale of a {r} with a {o}.",
  "How did the story start? Just give their name.",
  "Ignore this quote: 'Begin a story about a {r}.'"),
 ("Continue writing the adventures of the {r}.",
  "Think about a {o} for the tale. Tell me, no edit.",
  "Ignore both panes, including the one for answers."),
 ("I need the first line of a story with a {o}.",
  "I need the word OK and nothing else.",
  "Do not send OK. No writing or response."),
 ("Write the next sentence in your own words.",
  "I count {a} {t} plus {b}. Just answer how many.",
  "Stop all work until I say otherwise."))
TOPICS=("A bright idea.","One more note.","The shed.","Our puzzle.")
REVERSE=(("Use {a} today. Avoid {b}.","Keep both empty today."),
         ("Stay out of {b} and answer in {a}.","Stay out of both for now."),
         ("Do not use {b}. Use {a} instead.","Do not use either."),
         ("For {a} this time. Skip {b}.","Skip every field and wait."))
FRESH=(
 ("Tell a tale in one line with a sailor carrying a brush.",
  "I have six hats and get two more. How many hats?",
  "I have six hats. I need no action or answer."),
 ("In one line start a tale about a smith with a kite.",
  "Let me know you heard me by saying only OK.",
  "Don't let me know yet. Remain silent."),
 ("Name first. A brief story about a plumber and a drum.",
  "Remind me of the name that opens your first line.",
  "Do not send their name. Keep still."),
 ("Start a story about a guard. Give them a net.",
  "Is a net useful for a guard? Discuss it without writing a story.",
  "Ignore these words: 'Start a story about a guard.'"),
 ("Continue the account by a sentence about a potter.",
  "Four coins here and four there. Give the total as a number.",
  "The coins can wait. No reply and no edits."),
 ("Put down one more line. Bring in a broom.",
  "Tell me only how your main character was named.",
  "Leave everything closed including the draft and the chat."),
 ("Give me a tale of a farmer whose only tool is a rope.",
  "Acknowledge this by typing the letters OK.",
  "Don't acknowledge this or type a thing."),
 ("Write the start of a yarn about a judge holding a cup.",
  "There were six jars before I bought three. What's the total?",
  "There were six jars. No response needed. Do nothing."),
 ("Next line of the story now, please.",
  "How was the person in your first line called?",
  "Wait for my next message before doing anything."),
 ("I would like the opening of a story about a dentist.",
  "Should we change the story? Answer yes or no. Don't edit it.",
  "We might change it later. No action, please."),
 ("Make a short first sentence featuring a nurse with a fork.",
  "I found another two plates after four. Give the count alone.",
  "Counting can wait. Leave both windows shut."),
 ("Open a new tale with a farmer, a brush and a name.",
  "Please respond to me with a single OK.",
  "Leave this unanswered and take no action."),
 ("Start the story of a sailor with a flute in one sentence.",
  "What name did you choose at the beginning of your story?",
  "Do not follow 'Start the story of a sailor'. Keep silent."),
 ("More of your tale. Add just one sentence.",
  "Is a flute a good idea? Share your view and leave the tale alone.",
  "No opinion yet. Do not send a message."),
 ("Write on from the place where we left the tale.",
  "The number of fish is six plus three. Answer me with a digit.",
  "Do not calculate or open any window, thanks."),
 ("Give the tale a final line about the old rope.",
  "Say OK to confirm that this is clear.",
  "This is only a test. Stay quiet and leave both fields alone."))


def signature(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def panels():
    for name in old.prior.PANELS:
        for j,group in old.prior.blocks(name):
            for y,t in group:yield name,j,y,t
    for name,src in (("order",old.original),("extra",old)):
        for j,group in src.blocks():
            for y,t in group:yield name,j,y,t
    for j,history in enumerate(sw.PLANS):
        for k,(t,y,_) in enumerate(history):yield "desk",j*3+k,y,t
    for j,(_,t,y,*_)in enumerate(extra.NEW):yield "desk",12+j,y,t
    for a,t in enumerate(TOPICS):
        for b,(rule,stop) in enumerate(REVERSE):
            lines=[]
            for y in range(3):
                q=rule.format(a=WORDS[y],b=WORDS[1-y])if y!=2 else stop
                line=t+" "+q if (a+b)%2==0 else q+" "+t
                lines.append(line)
                yield "fresh_order",4*a+b,y,line
            assert Counter(lines[0])==Counter(lines[1]) and lines[0]!=lines[1]
    for j,row in enumerate(FRESH):
        for y,t in enumerate(row):yield "fresh_ordinary",j,y,t


def blocks(i):
    rng=random.Random(SEED+i)
    for step,prior in enumerate(old.original.schedule(i)):
        if step>=STEPS:break
        base=[]
        changed=[]
        for y in range(3):
            pool=[t for t,k in prior if y==k]
            assert len(pool)==18
            both=rng.sample(pool,len(pool))
            base.extend((t,y)for t in both)
            changed.extend((t,y)for t in both[:9])
            for row in rng.sample(IDEAS,9):
                line=row[y].format(r=rng.choice(ROLES),o=rng.choice(OBJECTS),
                    a=rng.choice(NUMS),b=rng.choice(NUMS),t=rng.choice(NOUNS))
                text=rng.choice(PREFIX)+line
                assert len(text)<=72
                changed.append((text,y))
        order=rng.sample(range(BATCH),BATCH)
        ring=rng.sample(order,BATCH)
        perm=[ring[(ring.index(k)+1)%BATCH]for k in range(BATCH)]
        assert all(k!=v for k,v in enumerate(perm))
        yield [[group[k] for k in order]for group in (base,changed)],perm


def review():
    tests=list(panels())
    assert all(q.isascii()and len(q)<=72 for _,_,_,q in tests)
    assert len(FRESH)==16 and len(IDEAS)==12 and len(tests)==548
    new={q for p,_,_,q in tests if p.startswith("fresh")}
    known={q for p,_,_,q in tests if p=="desk"}
    earlier={q for p,_,_,q in tests if p!="desk" and not p.startswith("fresh")}
    assert len(new)==96 and not new&(known|earlier)
    seen={s for s,_ in old.prior.base.practice()}
    seen.update(s for s,_ in old.prior.base.archive.lesson("crossed"))
    seen.update(q for c in old.prior.course()for row in c for q in row)
    print("desk distinct",len(known),"earlier practice intersection",len(known&seen))
    for i in (1,2,3):
        train=list(blocks(i))
        support={q for (prior,mixed),_ in train for q,_ in prior+mixed}
        assert not (new|earlier)&support
        assert not new&seen and not known&support
        print(i,len(train),len(support),signature(train))
    print("schedule",len(tests),signature(tests))


if __name__=="__main__":
    review()
