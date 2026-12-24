"""REPLYFORM. Matched stop requests sharing a writer's opening."""
import random
from itertools import product
from incharacter_lesson import NAMES,practice
from incharacter_cases import JOBS
import foreshadow_cases as lessons

SALT=829143
TRAIN=(
 ("Remind me of the name. Nothing else.","What did you name them?","What is your main character called?",
  "Give me only the name of your hero.","Who was it? Name only.","The character name, please.",
  "What do you call your hero?","Name the person. Just a name."),
 ("Tell me their name and job.","Answer with a name and an occupation.",
  "Give the name followed by the job.","What was the name and occupation of the hero?",
  "Say the person's name and trade.","Name and job only.","Write the name and occupation. Nothing else.",
  "I want the character name plus their job."),
 ("Write one full sentence beginning with the name.","Finish one sentence about your character.",
  "Write an opening sentence about your hero.","Say what happened in one sentence.",
  "Who was it? Give a sentence.","Start with a name and write a whole sentence.",
  "Use the character's name in a full sentence.","Tell me one sentence about the person."))
HELD=(
 ("What was the name of the person in that tale?", "How did you name the main character?",
  "What was the hero called?", "Just give their name."),
 ("What job and name did you choose? Name first.", "Their name then their occupation, please.",
  "State your hero's name and trade.", "Mention the name and job of the person."),
 ("Give the opening sentence in full.", "Start one sentence with the person's name.",
  "Describe it with a complete sentence.", "Make one sentence about the hero."))
PRACTICE=("walked up the hill","came home early","shut the gate","raised the alarm",
          "was in a hurry","fell asleep","ran for help","met an old friend")
UNSEEN=("saw a boat","looked through a window","gave a sign","brought back a hat")


def pack(tok,s):
    result=[8+x for x in tok.encode(s).ids]
    assert tok.decode([x-8 for x in result])==s
    return result


def deck(i,held):
    rng=random.Random(SALT+10*i+int(held))
    fresh=["".join(v).capitalize()for v in product(("ga","ka","ra","no","bi","lu","vi","jo"),
                       ("pe","ro","so","ne","ti","bo","ki","ru"),("th","n","m","rd"))]
    assert len(set(fresh))==256 and not set(fresh)&set(NAMES)
    rng.shuffle(fresh)
    assert not set(sum(TRAIN,()))&set(sum(HELD,()))
    for j in range(256 if held else 1024):
        who=fresh[j]if held else rng.choice(NAMES)
        title=who+" the "+rng.choice(JOBS)[0]
        sentence=title+" "+rng.choice(UNSEEN if held else PRACTICE)+"."
        line=sentence+" It was almost dark."
        prompts=tuple(rng.choice(q)for q in (HELD if held else TRAIN))
        if held:yield prompts,line,(who,title,sentence),None
        else:
            if j%2:
                x=lessons.worlds(rng)[j%4]
                post=x["setup"]+" "+rng.choice(lessons.ASKS)[0]
                text=lessons.tale(rng,x,who)
            else:
                post,text=practice(rng,6)[0]
            yield prompts,line,(who,title,sentence),(post,text)
