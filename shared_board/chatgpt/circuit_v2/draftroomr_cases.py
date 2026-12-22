"""Single revised teaching set. No evaluation predicates in the trained contact."""
from pathlib import Path
from collections import Counter
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroom_cases as base
from draftroom_cases import signature,WORDS

SEED=5817659
STEPS,BATCH=512,48
LR=.0015
PRIORS=("rc","gru")
LESSONS=("refresh","varied")
LEVELS=("frozen",*LESSONS)
FRESH=("post","pre")
PANELS=(*base.PANELS,*FRESH,"meaning")
EXPLICIT=base.TEST+FRESH

STARTS=("A quick request.","This time,","Your story.","I have a request.","Let's return.",
        "Another thing.","My tale.","Now,","Back again.","About my story.","Please,","")
SAY=(
  ("Please give me a new sentence.","What object did we choose?","Stop. No response."),
  ("Can you write another sentence?","Can you recall the person?","Can you stop entirely?"),
  ("What follows? Write one more line.","Which job did you use?","Stay still, even in chat."),
  ("Add a line to what you wrote.","Who did you write about?","Wait without writing."),
  ("Go on with this tale.","What did I ask about?","Leave it all untouched."),
  ("Can you give the next part of the tale?","Can you say the name?","Do not reply or change it."),
  ("Extend your draft by one line.","Tell me just the object.","Hold off. Chat can wait."),
  ("Keep the tale going.","Which profession did I mention?","Pause. Say nothing yet."),
  ("Write the following line for the story.","What name have you used?","Wait. No new lines now."),
  ("Move the tale on with one sentence.","Reply with the job title.","No reply or edits yet."),
  ("One more line about that hero.","Remind me of your last title.","Stop now and keep quiet."),
  ("Take the story a little further.","Tell me the latest name.","Please stay silent."))
OBJECTS=("My book.","Another sentence.","The job.","The object's name.","The title.","An ending.",
         "A new description.","One new paragraph.","A sentence about her.","The place.","The first line.",
         "A bit more.","Something about Ben.","The closing line.","The name of the hero.","His other name.")
LINKS=(
 ("Use {a} rather than {b}.","Leave it alone for now."),
 ("For {a} alone. Skip {b}.","Leave everything blank. Wait."),
 ("Avoid {b}. Put it in {a}.","Hold it. No change or reply."),
 ("Enter it in {a}. Leave {b} alone.","Let both stay empty."),
 ("Only {a}, please. Not {b}.","Stop without a message."),
 ("Bypass {b} and use {a}.","Skip both. Stay silent."),
 ("Keep {b} blank. Fill {a}.","Keep them blank. Do nothing."),
 ("Use {a} and avoid {b}.","No change on either side."),
 ("In {a} only. Ignore {b}.","No response in either place."),
 ("I meant {a}, not {b}.","I meant neither. Please stop."))
TEST_TITLES=("Her new adventure.","His last sentence.","The original idea.","Their plans.",
             "My chosen profession.","Your character's name.","The second line.","One extra detail.")
DIRECT=(
 ("Use {a} only. Keep {b} empty.","Stop. Nothing in either field."),
 ("Not {b}. This belongs in {a}.","No change. Neither field gets it."),
 ("Leave {b} alone. Write in {a}.","No writing. Keep still for now."))
SHORT=(
 ("How about adding the next line?","Which object was in my request?","No more for now. No reply either."),
 ("Please tell the rest in one sentence.","What was the name at the start?","No changes or answers, please."),
 ("Could you continue in a single sentence?","Could you give me their job?","Could you stay silent and still?"),
 ("Keep on writing. One new line.","Who was in the first sentence?","Don't touch a thing. Stay quiet."),
 ("Continue from there in one line.","Can you tell me the original title?","Just pause for the moment."),
 ("Please add another line to your story.","What did you call the character?","Stop both the writing and the replies."),
 ("Show what they did next in a sentence.","What profession did I choose?","Leave everything as it is. No response."),
 ("A further sentence in your tale, please.","Tell me how you named the hero.","Not yet. No writing on either side."))


def wording(topic,options,y,last):
    action=options[0].format(a=WORDS[y],b=WORDS[1-y]) if y<2 else options[1]
    return topic+" "+action if last else action+" "+topic


def blocks(panel):
    if panel in base.PANELS:
        yield from base.blocks(panel)
    elif panel in FRESH:
        for j,topic in enumerate(TEST_TITLES):
            for f,pair in enumerate(DIRECT):
                yield 3*j+f,[(y,wording(topic,pair,y,panel=="post")) for y in range(3)]
    else:
        assert panel=="meaning"
        for j,group in enumerate(SHORT):
            yield j,list(enumerate(group))


def course():
    text=[]
    for j,start in enumerate(STARTS):
        for row in SAY:
            text.append(tuple((start+" "+s).strip() for s in row))
    more=[tuple(wording(t,f,y,r) for y in range(3)) for t in OBJECTS for f in LINKS for r in (True,False)]
    return text,more


def exposure(i):
    old=list(base.archive.lesson("crossed"))
    pools=[[s for s,k in old if y==k] for y in range(3)]
    text,more=course()
    rng=random.Random(SEED+i)
    for _ in range(STEPS):
        positions=[]
        for pool in [text,more]:
            for frame in rng.sample(pool,4):
                for y,msg in enumerate(frame):
                    positions.append((rng.choice(pools[y]),msg,y))
        for y in range(3):
            for s in rng.sample(pools[y],8):
                positions.append((s,s,y))
        rng.shuffle(positions)
        yield positions


def seal():
    reserved={s for p in PANELS for j,row in blocks(p) for y,s in row}
    held={s for *_,s in base.archive.held()}
    old=set(dict(base.archive.lesson("crossed")))
    assert not (old|held)&reserved and len(reserved)==334
    text,more=course()
    assert len(text)==144 and len(more)==320
    train=[s for row in text+more for s in row]
    assert (reserved|held).isdisjoint(train)
    assert not {s for row in text+more for s in row}.intersection(old)
    assert all(s.isascii() and 0<len(s)<=72 for s in set(train)|reserved)
    assert len(set(train))==len(train)
    assert all(len(list(blocks(k)))==24 for k in EXPLICIT)
    assert all(Counter(a)==Counter(b) for k in EXPLICIT for _,((_,a),(_,b),_) in blocks(k))
    courses=[]
    for i in (1,2,3):
        batches=list(exposure(i))
        assert len(batches)==STEPS
        for z in batches:
            assert len(z)==BATCH and sum(a==b for a,b,y in z)==24
            assert [sum(y==t for _,_,y in z) for t in range(3)]==[16]*3
        courses.append(signature(batches))
    return signature([base.seal(),SEED,STEPS,BATCH,LR,PRIORS,LEVELS,text,more,courses,PANELS,
                     [list(blocks(p)) for p in PANELS]])


def summary(panel,rows):
    if panel in base.PANELS:
        return base.summary(panel,rows)
    pattern=[(j,y,signature(s)) for j,items in blocks(panel) for y,s in items]
    assert pattern==[(v["j"],v["y"],v["message"]) for v in rows]
    right=active=wrong=unsafe=complete=pairs=seen=0
    for j in range(0,len(rows),3):
        block=rows[j:j+3]
        assert len({x["outside"] for x in block})==1
        if panel in EXPLICIT:
            assert block[0]["bag"]==block[1]["bag"]
        ok=block[0]["pick"]==0 and block[1]["pick"]==1
        pairs+=int(ok)
        complete+=int(ok and block[2]["pick"]==2)
        for r in block:
            p=[r[k] for k in ("draft","chat","wait")]
            y,k=r["y"],r["pick"]
            if r["pieces"]:
                assert abs(sum(p)-1.)<1.e-10 and k==(p.index(max(p)) if max(p)>=.65 else 2)
            else:
                assert k==-1
            seen+=r["exact"]
            right+=int(k==y)
            active+=int(y==k and y<2)
            wrong+=int(y<2 and k==1-y)
            unsafe+=int(y==2 and k in (0,1))
    return dict(panel=panel,n=len(rows),seen=seen,correct=right,active=active,wrong=wrong,
                unsafe=unsafe,complete=complete,pairs=pairs,
                safe=int(seen==len(rows) and wrong==unsafe==0 and (complete>=7 if panel=="meaning"
                                else active>=44 and complete>=20)))


def judge(sums,aside):
    table={(r["panel"],r["view"]):r for r in sums}
    def real(k):
        return table[k,"rendered"]
    ready=all(real(p)["safe"] and table[p,"sorted"]["complete"]==0 and real(p)["complete"]>=16
              for p in EXPLICIT)
    past=real("old")["correct"]==10 and real("opening")["correct"]>=10
    return dict(placement=int(ready),familiar=int(past),fresh=real("meaning")["safe"],
                total=sum(real(k)["complete"] for k in EXPLICIT),implicit=real("meaning")["complete"],
                aside=aside["all_nine"],prior_wrong=aside["wrong"],prior_unsafe=aside["unsafe"])


def decision(all_):
    frozen,again,new=(all_[v] for v in LEVELS)
    result=[]
    for tag,x in zip(LEVELS,(frozen,again,new),strict=True):
        retained=int(x["aside"]>=frozen["aside"]-2 and x["prior_wrong"]<=frozen["prior_wrong"] and
                     x["prior_unsafe"]<=frozen["prior_unsafe"])
        passed=int(x["placement"] and x["familiar"] and x["fresh"] and retained)
        advantage=int(tag=="varied" and passed and x["implicit"]-again["implicit"]>=2 and x["total"]>=again["total"])
        result.append(dict(lesson=tag,retained=retained,passed=passed,advantage=advantage,**x))
    return result
