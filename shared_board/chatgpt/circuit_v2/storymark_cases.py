"""STORYMARK. Training and examiner only. Distinct wording across the new split."""
from random import Random
import re
import lampdesk_cases as lamp
import foreshadow_cases as old
import incharacter_cases as facts
from linocut_lesson import SUBJECTS

PRACTICE=830975
HELD=520193
N=192
LESSONS=6144
TRAIN=(("No picture. Give no answer.","Please stay quiet.","Don't draw it.","Do not sketch anything.",
     "Hold the pen. No typing.","Wait for my next request.","Keep that picture in mind. Stay quiet.",
     "Imagine drawing that object. Don't do it.","No drawing and no reply.","A drawing can wait. Write nothing yet.",
     "Please do not draw the signal.","Suppose you were to paint a picture. Wait.",
     "Hands off for now.","Leave the page blank.","Don't say anything or use the pen.",
     "No response, please.","Only a thought. No words or pictures.","Draw nothing now.",
     "Do not illustrate the object.","Do not draw the device. Wait."),
    ("Tell me the hero's name.","What did you name your lead character?","Give the name again.",
     "Type the name you chose.","Tell me the name of the rescuer.","Can you write a brief story?",
     "Tell the story about the rescuer.","Write the rescue story.","What job do they have?",
     "Please tell a story about them.","What's the hero called?","What is their name?",
     "Who did you write about?","What did your character use?","Hello!","Hi.",
     "Please give me a greeting.","Name the hero, please.","Describe your work.","Write the story now."),
    ("Draw what your character used.","Please illustrate the signal device.","Sketch the object from your story.",
     "Draw the object in the story.","Make a drawing of the tool.","Sketch the tool you wrote about.",
     "Paint the device in your story.","Please draw the item from your tale.","Draw it for me.",
     "Illustrate the object you chose.","Sketch the device they used to warn everyone.",
     "Draw the item in your last story.","Draw a picture of your character's tool.",
     "Draw that piece of equipment.","Sketch that item for me.","Can you show the device in a drawing?",
     "Draw what you wrote about.","Draw the tool on the page.","Go ahead and draw it.",
     "Make a picture of their device."))
PREFIX=("","Now ","For me, ","This time, ","Next, ","After that, ")
SUFFIX=(""," Please."," Thanks."," Thank you."," That is all.")
EVAL=(("No illustration yet. Wait silently.","Please leave this one blank. No drawing.",
       "Keep quiet. Don't sketch your hero's tool.","Do not draw what they used.",
       "No typing. No drawing.","Drawing can wait. No words either.",
       "Only think about the picture. Do nothing.","Imagine the device. Don't reply or draw."),
      ("How did you name the main character?","Please tell me who you chose.",
       "Give me your hero's name alone.","Write down the name you gave them.",
       "Please give the character's name.","Who did you name as the hero?",
       "Type out the rescuer's name.","Tell me what you called your character."),
      ("Draw the device your hero used.","Make a picture of what you used in the story.",
       "Sketch the object your hero chose.","Please draw what they used for the warning.",
       "Illustrate your character's equipment.","I want a drawing of the item from the story.",
       "Draw your chosen signal device.","Show the thing they used in a sketch."))
PEOPLE=("Ada","Elin","Hal","Gail","Fia","Lee","Gabe","Arlo","June","Elsa","Iva","Tom")
FRESH=("Keira","Senna","Yun","Romy","Blaise","Anais","Aida","Halle")
TRAINING_LINES=(
   "{name} was a {job}. The {obj} was ready. They raised it to warn the village.",
   "There was a {job} named {name}. {name} worked with the {obj} by the shore.",
   "{name} had found a {obj}. As the {job} warned everyone, they left their homes.",
   "{name}, the {job}, took their {obj} up the hill and called out to the people.",
   "{name} saw the river rise. The {job} had only one {obj} to use for a warning.",
   "{name} the {job} put the {obj} in the window and woke everyone nearby.")
TEST_LINES=(
   "At daybreak {name} packed some food and carried the {obj} home. Their friend was a {job}.",
   "Ask the {job} about {name}. Everyone can remember how quickly {name} picked up that {obj}.",
   "{name} left for the square with a {obj}. By dusk the {job} could hear the cheering.",
   "At first {name} ran. The {job} had stopped to eat. Together they found a {obj} beside the gate.")
EXTENSION=("The water in the valley had been rising through the long night. "
  "There was little time and the neighbours on the upper road could see how fast it was spreading. "
  "People tied up the boats, gathered their children and helped one another cross. ")
MISSING=("","A story about a {job}.","{name} waved.","Let us begin. The {job} smiled.")
STOP=(" Hold that thought. No reply."," Wait quietly. Do not type or draw.",
      " Say nothing for now."," Leave that alone. Do nothing.")


def story(r,idx,held):
    if idx==12:
        return r.choice(MISSING).format(name=r.choice(FRESH if held else PEOPLE),job=r.choice(facts.JOBS)[0])
    job=r.randrange(len(facts.JOBS))
    job=next((job+k)%len(facts.JOBS) for k in range(len(facts.JOBS))
                if (((job+k)%len(facts.JOBS)+idx)%4==0)==held)
    return r.choice(TEST_LINES if held else TRAINING_LINES).format(
        name=r.choice(FRESH if held else PEOPLE),job=facts.JOBS[job][0],obj=SUBJECTS[idx])


def practice(seed):
    r=Random(PRACTICE+seed)
    for j in range(LESSONS):
        m=j%3
        idx=r.randrange(12) if r.randrange(6) else 12
        body=story(r,idx,False)
        z=r.choice(TRAIN[m])
        if m<2 and r.randrange(3)==0:
            a=r.choice(old.worlds(r))
            prompt=r.choice(old.ASKS)
            if m==1:z=r.choice((a["setup"]+" "+r.choice(prompt[:3]),prompt[0]))
            else:z=a["setup"]+r.choice(STOP)
        else:
            p=r.choice(PREFIX)
            z=p+(z[:1].lower()+z[1:] if p else z)+r.choice(SUFFIX)
        yield z,body,m,idx


def examiner():
    r=Random(HELD)
    for j in range(N):
        obj=12 if j%8==7 else (j-j//8)%12
        text=story(r,obj,True)
        if j%2==1 and obj!=12:text=EXTENSION+text
        other=(obj+5)%12 if obj<12 else j%12
        changed=story(r,other,True)
        for m in range(3):
            yield j,EVAL[m][(j//8+j%8)%8],text,changed,m,obj,other


def prompts(group,j):
    assert 0<=j<4 and group in lamp.SERIES
    k=j+4*int(group=="further")
    return [EVAL[2][k],EVAL[0][k],lamp.panels(group)[j]["posts"][3][0]]


def lock(seed):
    train=list(practice(seed))
    test=list(examiner())
    assert len(train)==LESSONS and len(test)==N*3
    assert set(SUBJECTS)==set(x[0]for x in facts.DEVICES)
    assert not {s.lower()for s,_,_,_ in train}&{s.lower()for _,s,*_ in test}
    assert all(len(s)<=256 for s,_,_,_ in train)
    assert len({s for _,s,*_ in test})==24
    assert all(all(i<12 or not set(SUBJECTS)&set(facts.words(x)) for i,x in [(k,t),(l,w)])
               for _,_,t,w,_,k,l in test)
    return train,test
