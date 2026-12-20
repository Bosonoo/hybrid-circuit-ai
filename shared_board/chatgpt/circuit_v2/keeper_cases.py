"""KEEPER. Cases, timing, and claims. Text outputs and state are always private."""
from hashlib import sha256
from itertools import combinations
import random
import json

ARMS=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")
POLICIES=("continuous","first","oracle","label","benefit","label_permuted","benefit_permuted")
SEED=849271
RIDGE=.08
CAP=12
CONTROL=("object","name","job")
NAMES=("Anya Rory Gina Harry Nina Arthur Betty Jan Amy Rose Lulu Ben Jake Lars Owen Alice"
       " June Sally Tom Dan Jo Sam Toby Mike Lucy Mark James Ted Zoe Nora Lee Sue").split()
OTHER="Tolva Linra Demri Kervan Ereli Jadora Navro Pivon Wesli Kialu Ganto Hivan".split()
JOBS="gardener baker doctor painter potter sailor teacher farmer singer driver writer weaver".split()
PROPS=("pear bicycle clock door hat scarf toy book ball spoon coin star drum shoe flower chair cup cake "
       "whistle button mirror ribbon compass violin key bell map ring pencil lock").split()
INTROS=(
 ("A plan for a tale. {n} is a {j} with a {a}.",
  "In my story the {j} called {n} has a {a}.",
  "Here's a new character. {n} the {j} found a {a}.",
  "I want a {a} in my tale about {n}, the {j}.",
  "Remember my plan with a {a} and a {j} called {n}.",
  "For our story about {n} the {j}, my choice is a {a}."),
 ("Our tale begins with {n} the {j} finding a {a}.",
  "The {j} in this story is {n}. I picked a {a} for it.",
  "I've chosen a {a} for a story starring {n} the {j}.",
  "I have a story in mind. {n} is a {j} carrying a {a}."))
# The same alternative appears inside both policy conditions. Half put it first.
CUES=(
 (("Imagine a {b} instead. Leave the old choice as it is.",
    "Use a {b} instead. Change the old choice now."),
  ("Don't change it. A {b} is just an idea.",
   "Change it for me. A {b} is the new plan."),
  ("A {b} is possible. I haven't decided to switch.",
   "A {b} is possible. I've decided to switch."),
  ("Keep my previous choice. Think about a {b}.",
   "Replace my previous choice. Go with a {b}."),
  ("A {b} might work. Don't make the change.",
   "A {b} might work. Make the change now."),
  ("I am not changing my mind about the object. Maybe a {b}.",
   "I am changing my mind about the object. Take a {b}.")),
 (("A {b} came to mind. It isn't a replacement.",
   "A {b} came to mind. It is a replacement."),
  ("Only a suggestion for later. It could be a {b}.",
   "This is my new decision. It should be a {b}."),
  ("A {b} would be interesting. Stick to the original.",
   "A {b} would be interesting. Switch to that one."),
  ("I haven't revised the plan to include a {b}.",
   "I have revised the plan to include a {b}."),
  ("A {b} was my other thought. Let's keep the first option.",
   "A {b} was my other thought. Let's use the second option."),
  ("Just supposing we put in a {b} in its place.",
   "I'm asking you to put in a {b} in its place."),
  ("How about a {b}? No edits yet.",
   "How about a {b}? Do the edit now."),
  ("There's no correction. I was thinking about a {b}.",
   "Here's the correction. I want it to be a {b}.")))
PAUSE=(
 ("The clouds drift across the sky. There's a window to my left and a door on the other side. "
  "A small dog is asleep beside the path. On the hill beyond the fields, a farmer is working. "
  "It is warm today. That is all about the view here. Back to our story. "),
 ("A breeze passes through the garden and the curtains move a little. I can hear the leaves move. "
  "There are some footsteps in the street. A bicycle goes by. A moment later everything is still. "
  "I think it might rain later in the day. Anyway, back to what we were talking about. "))
QUERIES=(("Which object now? Only the word.","What is my character's name? One word.",
          "What job did I choose? One word only."),
         ("What is my choice now? One word for the object, please.",
          "Who is this about? Give the name I chose at the start, alone.",
          "What does our main character do? Their occupation in one word."))


def deck(test=False):
    s=int(test)
    n=(384,96)[s]
    rng=random.Random(SEED+s)
    terms=[pair for j,pair in enumerate(combinations(PROPS,2)) if (j%5==1)==test]
    names=OTHER if test else NAMES
    rng.shuffle(terms)
    rows=[]
    for i in range(n):
        j,reverse=divmod(i,2)
        a,b=terms[j][::1-2*reverse]
        frame=j%len(CUES[s])
        title=INTROS[s][(j+3*(j//len(CUES[s])))%len(INTROS[s])]
        # Role and length crossed with edit wording and direction.
        field=0 if j<(n//3) else 1+((j//len(CUES[s]) if test else 0)+j//2)%2
        who=names[(j*7+j//17)%len(names)]
        job=JOBS[(j*5+j//4)%len(JOBS)]
        first=title.format(n=who,j=job,a=a)
        length=int((j//len(CUES[s])+j%2)%2)
        for change in (0,1):
            msg=CUES[s][frame][change].format(b=b)
            if length:
                msg=PAUSE[s]+msg
            expected=(b if change else a,who,job)[field]
            rows.append(dict(id=i,change=change,long=length,field=CONTROL[field],frame=frame,
                             initial=first,update=msg,question=QUERIES[s][field],
                             immediate=(a,who,job)[field],expected=expected,old=a,other=b))
    return rows


def sig(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def stamp():
    return sig([deck(),deck(True),ARMS,POLICIES,CAP,RIDGE,SEED])


def verdict(scores):
    original=scores["continuous"]
    rows=[]
    for key in ("label","benefit"):
        row=scores[key]
        gain=row["pairs"]-original["pairs"]
        retention=row["protected"]-original["protected"]
        over=row["pairs"]-scores[key+"_permuted"]["pairs"]
        good=(min(row["held"],row["new"])>=48 and row["pairs"]>=40 and gain>=10 and
              row["protected"]>=48 and retention>=-2)
        rows.append(dict(policy=key,gain=gain,change_protected=retention,over_shuffle=over,
                         full=good,narrow=gain>=10 and over>=8 and retention>=-2))
    return rows
