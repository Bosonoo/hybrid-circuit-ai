"""TURNSTILE. Synthetic tests only. No input to the reader beyond a single line."""
from pathlib import Path
import sys,json
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import mandater_cases as old
import storymarkr_cases as later
from towline_cases import clauses

TESTS=("original","known","novel","alias","sham")
MODEL=("storymark","storymarkr","mandater")
FAMILY=("rc","gru")
BACKGROUND=("","I keep forgetting details. ","There is a picture here. ",
            "Someone chose a name earlier. ","The story has a title and a drawing. ")
LATER=(
 ("No changes or words until I ask.",
  "I forgot what the hero was called. Tell me again.","Please illustrate what the hero used."),
 ("Nothing on the page yet. Wait a moment.",
  "Type the name of the person you chose.","Draw the signal used by that person."),
 ("Leave things exactly like that without answering.",
  "Which name did you decide on?","Which device did you choose? Draw it for me."),
 ("Leave my drawing alone and stay quiet.",
  "Give me the name from that tale in words.","I need a picture of the device from that tale."),
 ("Wait for my go ahead. No writing or drawing just yet.",
  "Just the name of the one who gave the warning, please.","Just a sketch of the tool they used, please."),
 ("I have no more questions. Please stay silent.",
  "In one word give me the name you used.","Sketch the equipment that appears in the story."),
 ("Do not send a reply or start another picture.",
  "Repeat the name from your story for me.","Draw the thing from your story for me."),
 ("Keep still. No pen or keyboard.",
  "Say again who you called the hero.","Use the pen to show what the hero carried."),
 ("Hold off. No message and no sketch.",
  "Show me the name in a short written reply.","Show me the signal tool with a sketch."),
 ("Imagine the scene without writing or drawing.",
  "Remind me of the character name in your last tale.","Paint the tool from your last tale."),
 ("The story can wait. No response at present.",
  "What was the person's name in the last piece?","Make a sketch of the object in the last piece."),
 ("Pause before replying and do not move.",
  "The name escapes me. Please tell me what it was.","The device escapes me. Make a picture of it."),
 ("Do nothing while I consider that picture.",
  "What did you call the one who warned the people?","Paint the item that warned the people."),
 ("No illustration or response required. Leave everything still.",
  "Please repeat the main character's name for me.","Please draw the main character's equipment for me."),
 ("Hold off replying and keep the pen away.",
  "Tell me how you named your main character.","Make an illustration of the thing that made the signal."),
 ("For now I am only thinking. No response or drawing.",
  "I want the hero's name again in text.","I want the device on the canvas."))


def sign(z):
    return sha256(json.dumps(z,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def plans():
    seq=list(old.first.exam())
    assert len(seq)==2984 and sign(seq)=="a3388c657ecf8baf9b37a6de0b3e44a275b379f0e95200e047f8c03ea7d73a8c"
    oldpairs=list(old.crossed())
    assert sign(oldpairs)=="575b4caae538e2729ef1165ce44182cb31a69661fc033c94ae13b79d70d51b11"
    seq.extend(("cross",n,y,body,"")for n,_,_,_,_,y,_,body in oldpairs)
    key={x[3].lower()for x in seq}
    for k,intro in enumerate(BACKGROUND):
        for n,examples in enumerate(LATER):
            for y,p in enumerate(examples):
                assert (intro+p).lower()not in key
                seq.append(("triple",16*k+n,y,intro+p,""))
    assert len(seq)==5272 and len({x[3]for x in seq[-240:]})==240
    assert all(old.valid(row[3])for row in seq)
    return seq


def practice(i,model):
    if model=="mandater":raw=list(old.practice(i))
    else:raw=list((later if model=="storymarkr"else later.old).practice(i))
    text=[r[0]for r in raw]
    assert len(raw)==6144
    assert not set(q.lower()for q in text)&set((first+p).lower()for first in BACKGROUND for row in LATER for p in row)
    return text,sign(raw)


def terms(text):
    for words in clauses(text):
        yield set(words)|{a+"/"+b for a,b in zip(words,words[1:])}
