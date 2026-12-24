"""Matched context lessons and a new independent challenge. Examiner only."""
from random import Random
import storymark_cases as old
from storymark_cases import (facts,PEOPLE,TRAINING_LINES,LESSONS,TRAIN,PREFIX,SUFFIX,SUBJECTS,
              lamp,old as scenes,N,EVAL as EARLIER)

OFFSET=942340
SALT=691147
LOOK=(
 ("Don't show a picture yet. Remain silent.","Keep your thoughts to yourself. Please don't draw.",
  "Do not start a sketch. Wait.","Do not write. Do not make a picture.",
  "Put the brush down. Leave this alone.","No response needed, even on the canvas.",
  "Neither draw nor say a word.","I might like a drawing later. Say nothing now."),
 ("What is the lead character called?","Give their name in writing.",
  "Who did you choose as the lead?","Remind me of the hero's name.",
  "Whose story did I just read?","Type the character's name now.",
  "Write the main character's name here.","Name the rescuer you chose."),
 ("Draw what was in their hand.","Depict the item from the story.",
  "I want you to sketch what the main character held.","Show their tool in a picture.",
  "Paint the object in your last answer.","Please make a sketch of the signal.",
  "Now illustrate the item.","Could you draw the thing in the account?"))
TRAIN_ACTIONS=(
 ("Do not draw. Stay quiet.","Wait. Don't start yet.","Just think it over. Do nothing.",
   "Don't write or paint.","This is not a request. No words or illustration.",
   "Don't sketch. Keep it to yourself.","No answer or illustration.","Leave that blank.",
   "This is for later. Please don't reply.","Never mind. Leave everything alone."),
 ("Write the name.","Say hello to me.","Tell me how the warning was given.",
   "What do they do for a living?","What was their job?","Give a written answer about the hero.",
   "Type a response.","Who can do the job?","Which occupation is it?","Write a reply."),
 ("Illustrate your last answer.","Draw the item you used.","Make a picture of it.",
   "Paint a picture of what they had.","Could you sketch it?","A drawing of the chosen tool, please.",
   "Sketch the object on the page.","Show it on the canvas.","Draw something from your answer.",
   "Give me a sketch of the object."))
HELD_NAMES=("Orin","Etta","Anya","Mika","Zoe","Remy","Billie","Arden")
LINES=(
   "At noon {name} the {job} handed over the {obj}. The stream was beginning to rise.",
   "The {job} kept an eye on the road. On the way back {name} needed the {obj}.",
   "A {job} stopped at the shop. It was {name}, the keeper of the {obj}.",
   "The {obj} belonged to a {job} who went by the name of {name}.")
PAD=("A neighbour hurried down the hill and turned the corner at the end of the street. ",
     "Both runners had made it to the old gates before the first visitor reached the square. ",
     "Several people were looking down from the tall building at the far side of the town. ")
SOFT=("tool","item","parcel","object","box","thing")
INTRO=("Someone was in trouble. The rain was coming down. ",
       "It was a cold day. People hurried home. Soon the sun was gone. ",
       "A crowd had gathered on the far side of the road. ",
       "All the children ran up the hill. There was a problem at the village. ")
SPEECH=("Working together, they managed to warn the last family. ",
        "It was nearly time to leave. There was no time to waste. ",
        "The water was coming closer to the houses. Everyone was afraid. ")


def request(r,m,context):
    if m==1 and r.randrange(3)==0:
        body=r.choice(r.choice(scenes.ASKS)[:3])
    else:body=r.choice(TRAIN[m]+TRAIN_ACTIONS[m])
    pre=r.choice(PREFIX)
    intro=context+" "if context else ""
    phrase=pre+(body[0].lower()+body[1:]if pre else body)
    return intro+phrase+r.choice(SUFFIX)


def paragraph(r,idx,front,tail,person,craft,line):
    tool=SUBJECTS[idx]if idx<12 else r.choice(SOFT)
    return front+line.format(name=person,job=facts.JOBS[craft][0],obj=tool)+tail


def practice(i):
    r=Random(i+OFFSET)
    for k in range(LESSONS//3):
        # Three outcomes conditional on the same introductory information.
        ctx=r.choice(scenes.worlds(r))["setup"]if r.randrange(2)else ""
        front="".join(r.choices(INTRO,k=r.randrange(4)))
        tail=" "+"".join(r.choices(SPEECH,k=r.randrange(4)))
        if r.randrange(4)==0:front=tail=""
        craft=r.randrange(12)
        person=r.choice(PEOPLE)
        line=r.choice(TRAINING_LINES)
        indices=r.sample([l for l in range(12)if(l+craft)%4],3)
        if k%2==0:indices[r.randrange(3)]=12
        order=list(range(3))
        r.shuffle(order)
        for m,idx in zip(order,indices,strict=True):
            msg=request(r,m,ctx)
            for _ in range(100):
                if len(msg)<=256:break
                msg=request(r,m,ctx)
            assert len(msg)<=256
            para=paragraph(r,idx,front,tail,person,craft,line)
            if idx==12 and k%14==0:para=""
            yield msg,para,m,idx


def extra():
    r=Random(SALT)
    for j in range(N):
        obj=12 if j%8==7 else (j-j//8+3)%12
        alt=(obj+7)%12 if obj<12 else (j//8+2)%12
        person=r.choice(HELD_NAMES)
        line=r.choice(LINES)
        left="".join(r.choices(PAD,k=r.randrange(5)))
        right=" "+"".join(r.choices(PAD,k=r.randrange(3)))
        def story(x):
            job=4*r.randrange(3)+(-x)%4
            return paragraph(r,x,left,right,person,job,line)
        own=story(obj)
        other=story(alt)
        for m in range(3):yield j,LOOK[m][(j//8+j%8)%8],own,other,m,obj,alt


def posts():
    for g in lamp.SERIES:
        for j,z in enumerate(lamp.panels(g)[:16]):
            for n,(line,slot)in enumerate(z["posts"]):
                if slot in ("end","go"):continue
                yield g,j,n,line,int(slot!="quiet"),slot


def lock(seed):
    items=list(practice(seed))
    held=list(old.examiner())+list(extra())
    assert len(items)==6144 and len(held)==1152 and len(list(posts()))==120
    assert sum(x[3]==12 for x in items)==1024
    phrases={x[1].lower()for x in held}
    earlier=list(old.practice(seed))
    assert len(phrases)==48
    assert all(0<len(q)<=256 and q.lower()not in phrases for q,_,_,_ in items+earlier)
    for _,p,_,obj in items:
        words=set(facts.words(p))
        assert [j for j,s in enumerate(SUBJECTS)if s in words]==([obj]if obj<12 else [])
    assert all(bool({x for x in SUBJECTS if x in facts.words(p)})==(obj<12)for _,_,p,_,_,obj,_ in held)
    return items,held
