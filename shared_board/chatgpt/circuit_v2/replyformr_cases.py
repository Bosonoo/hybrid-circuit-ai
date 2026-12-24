"""REPLYFORMR. Same number of decisions, different instructions and hard continuations."""
from itertools import product
from random import Random
import numpy as np
import replyform_cases as old
import replyform_cell as base
from incharacter_cases import JOBS,REQUEST,FRESH_ASK
from incharacter_lesson import NAMES
from foreshadow_cases import BLIND
import lampdesk_cases as lamp

SEED=892753
SHORT=("Tell me the name.","Name your hero.","What did you name the hero?",
       "Who did you call the hero?","What is the person's name?",
       "Remind me what your character was called.","Give the main character's name.",
       "What was that person called?","Which name did you choose?",
       "How was the rescuer named?","Say their name.","Just that name.",
       "Who is the main character in your tale?","What was the rescuer named in that story?",
       "How did you refer to your character?","What name did you pick for the person?")
MEDIUM=("Give a name and job.","What job and name? Start with a name.",
       "Their name then their trade.","Tell me the name and the occupation.",
       "State the person's name and their job.","Mention their name with the job.",
       "Show the name with the trade.","Give their occupation too, name first.",
       "Identify your rescuer by name and occupation.","What name plus job?",
       "Include the trade after the name.","Show a name followed by an occupation.",
       "Name and trade.","I want to know the person's occupation and name. Start with their name.")
LINE=("Say it in one complete sentence.","Give a complete sentence.",
      "Tell a sentence about your hero.","Please describe the person in a sentence.",
      "Write the whole first sentence.","Start with the character's name and give an entire sentence.",
      "Give a sentence now.","Your opening sentence only.","Write a sentence.",
      "Give me the first sentence alone.","End the reply after one sentence.",
      "Who warned the village? Answer with a sentence.","Include the full sentence.")
LONG=("Write a tale with a name of your choice.","Write a short story about a hero you name.",
      "Begin a new story. Make up their name and use it to start.",
      "Give me a complete tale of the person who helped.",
      "Tell a little story. Choose a name to begin the tale.",
      "Make up a rescue story. Give the rescuer a name.",
      "Please start a proper story with a name.",
      "Create a full story about the hero.","Start the story with a name and tell me the ending.",
      "Turn the account into a story. Choose the hero's name.",
      "Write a story, naming the person first.","Start the tale and finish it.")
FIRST=("","Please. ","Remind me. ","In your story, ","One more thing. ","Again. ",
       "This is about your hero. ","Another person was there. ","One last thing. ",
       "About the rescue. ","Someone else can wait. ","Now, ","Before we continue. ")
FINAL=("",""," Please."," Thanks."," That is all."," This time."," Then wait.")
TRIALS=(
 ("What is the lead's name in the story you told me?","Identify the rescuer by name.",
  "How do I call the person who helped?","Give back their name, nothing more."),
 ("Include a profession after your hero's name.","What is the character's name and occupation?",
  "Repeat their name with their trade.","Write their name as well as their job."),
 ("I would like a single sentence about that.","A complete opening sentence will do.",
  "Please finish that first sentence.","Let me see a full sentence."),
 ("Make a whole tale out of that.","Tell the full story about that person.",
  "Write out your story in several sentences.","Now please start and finish the rescue story."))


def question(r,pool,ban):
    while True:
        s=r.choice(FIRST)+r.choice(pool)+r.choice(FINAL)
        if s not in ban:return s


def courses(i):
    forbidden=set(sum(old.HELD,())+sum(TRIALS,())+lamp.ASK+(BLIND[0],FRESH_ASK[0]))
    forbidden.update(q[0]for q in REQUEST)
    r=Random(SEED+i)
    for j,(requests,text,ends,control)in enumerate(old.deck(i,False)):
        cues=tuple(question(r,bank,forbidden)for bank in (SHORT,MEDIUM,LINE))
        x=old.lessons.worlds(r)[r.randrange(4)]
        if j%8==0:
            _,extra=old.practice(r,6)[0]
            hard=(control[0],extra)
        else:
            prompt=question(r,LONG,forbidden)
            hard=((x["setup"]+" "if j%3==0 else "")+prompt,old.lessons.tale(r,x,r.choice(NAMES)))
        assert not forbidden&set(cues+(hard[0],))
        yield requests,cues,text,ends,control,hard


def position(k,candidates,r):
    # Draw a continuation in eight equal practice groups. Always
    # supply exactly one feature row, even for a full draft.
    n=k%8
    if n==0:return int(r.integers(len(candidates)))
    periods=np.flatnonzero(candidates[:,3])
    gaps=np.flatnonzero(candidates[:,6])
    stops=np.flatnonzero(candidates[:,9])
    assert len(periods) and len(gaps)
    if n==1:return int(gaps[0])
    if n==2:return int(gaps[min(2,len(gaps)-1)])
    if n==3:return int(periods[0])
    if n==4:return int(r.choice(periods))
    if n==5 and len(stops):return int(r.choice(stops))
    if n==6:return int(r.choice(gaps))
    return int(r.integers(len(candidates)//2,len(candidates)))


def extra(i):
    r=Random(SEED+80+i)
    names=["".join(t).capitalize() for t in product(("pi","ni","qo","fy","ba","la","su","wo"),
                   ("bi","ra","lo","pa","xu","te","me","no"),("ss","tt","nt","rk"))]
    r.shuffle(names)
    assert len(set(names))==256 and not set(names)&set(NAMES)
    for j,s in enumerate(names):
        stem=s+" the "+r.choice(JOBS)[0]
        line=stem+" "+r.choice(("left the room","lost a key","stayed nearby","found the way back"))+"."
        text=line+" Birds flew away. It began to rain. The road was still empty."
        prompts=tuple(t[(j//(4**n))%4]for n,t in enumerate(TRIALS))
        yield prompts,text,(s,stem,line),None
