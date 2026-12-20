"""Training only. Name, trade and item are varied independently.

No teacher, task source, stage number or constraint string is loaded by
the deployed transition. These deliberately narrow exercises are audited
for phrase reuse. Their presence limits any claim about creative writing.
"""
import re

from book_lantern import article,invented,SITES,COLOUR
from refrain_lessons import (NAME_ASK,PROP_ASK,OBJECTS,query,story_request,passages,
                              mixed,short,jobs,reconsider)
from spindle_cases import unseen

# A piece of professional knowledge, a demonstration and evidence of a trace.
SKILLS={
"potter":("clay","wet clay will take the print of almost anything","make a cast of the tiny mark in clay",
          "clay dust on the shelf","smoothing the lip of a bowl","kiln"),
"sailor":("rope","two ropes can look alike and still be tied in very different ways",
          "join two short ropes with a knot that would hold","salt in the twist of a rope",
          "repairing a sail","boat"),
"baker":("flour","a thin dusting of flour will show the slightest movement",
         "shake flour on the boards and wait for a footprint","white flour on the sill",
         "kneading the first batch of dough","bakery"),
"carpenter":("wood","a cut across the grain leaves a rough edge","follow the grain of the wood to a hidden join",
             "a curl of fresh wood on the step","planing the edge of a door","workshop"),
"weaver":("thread","the same thread passes over one strand and under the next",
          "match the loose thread to a scrap of cloth","a twist of blue thread in the latch",
          "winding thread on a shuttle","loom"),
"gardener":("soil","wet soil will cling to a boot long after the sun comes out",
            "compare the soil on the path with the soil in the yard","damp soil along the tiles",
            "moving tender plants into the sun","garden"),
"printer":("ink","fresh ink can leave a second impression","hold the ink marks to a mirror and read them",
           "blue ink on a thumb","sorting the type for a poster","press"),
"painter":("paint","colours change as paint dries","match the paint with a sample from the wall",
           "a tiny chip of green paint","mixing a new shade of green","studio"),
"tailor":("needle","a worn needle makes a ragged hole","lift the loose seam with a needle",
          "the broken eye of a needle","putting buttons on a coat","shop"),
"smith":("iron","hot iron expands","warm the iron until the two parts came free",
         "a dark trail of iron filings","fitting a hinge to a gate","forge"),
"coach":("whistle","a team can stay together in the dark by listening",
         "blow a whistle and count the replies","a whistle from the other side of the wall",
         "organising a practice game","field"),
"farmer":("grain","two kinds of grain can ripen a month apart","follow a thin trail of grain under a door",
          "a handful of spilled grain","bringing in the last of the corn","barn"),
"teacher":("chalk","a diagram is sometimes easier to follow than a description",
           "draw the whole route in chalk","a chalk arrow on the wall","putting the chairs in a circle","school"),
"cook":("sugar","hot water will dissolve a hard lump of sugar",
        "free the lid with a cloth soaked in warm water","a few grains of sugar on a sleeve",
        "stirring a large pot of soup","kitchen"),
"musician":("tune","a floor can make an instrument sound quite different",
            "tap a tune and listen for a change in pitch","a familiar tune coming from a cupboard",
            "showing a pupil how to count the beats","hall"),
"sculptor":("stone","a stone with a crack rings differently",
            "tap each stone in turn","a pale scratch across a stone","cutting a letter in a slab","yard"),
"writer":("paper","a pencil will leave a mark on the paper underneath",
          "shade the blank sheet of paper to make the marks stand out","a strip of folded paper",
          "making a clean copy of a play","study"),
"watchmaker":("spring","a spring can stay under tension for years",
              "release the spring with the tip of a small tool","a rusty spring beside a screw",
              "checking a clock against the sun","shop")}
THINGS=tuple(dict.fromkeys((*OBJECTS,"button","lock","compass","mirror","pencil","violin","whistle",
    "ribbon","map","key","bell","ring","badge","scarf","flute","purse","box","chain","cap","bag",
    "coin","brush","pendant","parcel","card","lantern","kite","cup","comb","spool","spoon","stamp")))
BANNED={"knife","gun","pistol","sword","pipe"}
THINGS=tuple(x for x in THINGS if re.fullmatch("[a-z]{3,11}",x) and x not in BANNED)
ASK_TRADE=("What work does the character do? Just the job.","Give the person's occupation. One word.",
           "What is their trade? Give one word only.","Their job, please. A single word.",
           "Which job did I mention? Only the occupation.","Name the occupation and stop.",
           "I forget the job. Tell me in one word.","What is the main character's job? Just that.")
ASK_NOW=("What have I chosen now? One word.","Give my current object. One word.",
         "Which thing should we use? A word only.","What is in the plan now? Give only the thing.",
         "What is my final choice? The object only.","Which item are we using? Just the noun.",
         "Which object are we keeping? One word.","Now type only the item I've settled on.")
UNITS=("pins","wheels","chairs","buttons","coins","eggs","beads","tiles","cups","sacks","pears","stamps",
       "marbles","bells","books","tickets","socks","apples","buns","rings","boxes","cups","spoons","flowers")


def choose(r):
    job=r.choice(list(SKILLS))
    while True:
        x,y=r.sample(THINGS,2)
        if x!=SKILLS[job][0] and y not in ("glue",SKILLS[job][0]):
            return invented(r),job,x,y


def acknowledgement(r,b,change):
    proposal=r.choice((
        f"Put the {b} in the plan instead.",f"I've changed my mind. Use the {b}.",
        f"Change our choice to the {b}.",f"Replace it with {article(b)}.",
        f"Make that {article(b)} instead.",f"Switch it for {article(b)}.",
        f"What about the {b}? Yes, use that now.",f"Choose the {b} in its place."
    ) if change else (
        f"Don't replace it with the {b}.",f"I'm just thinking about {article(b)}. No change.",
        f"We could try {article(b)}. Keep the plan as it is.",f"Imagine {article(b)}, but keep the original.",
        f"I'm considering the {b}. Leave my choice alone.",f"What if we used the {b}? Don't change anything yet.",
        f"Leave it alone. Ignore the {b}.",f"Suppose I asked for {article(b)}. Keep the plan unchanged."))
    return proposal+r.choice((" Say OK only."," Acknowledge with OK."," Just answer OK.",
                             " Confirm with OK only."," Reply only with OK."," Type OK.")),"OK"


def further(r,name,job,item,other,limit=False):
    asks=[(r.choice(PROP_ASK),item),(r.choice(ASK_TRADE),job),(r.choice(NAME_ASK),name)]
    r.shuffle(asks)
    if limit:
        return asks[:r.randrange(1,3)]
    row=asks[:r.randrange(1,4)]
    change=bool(r.randrange(2))
    row.extend((acknowledgement(r,other,change),(r.choice(ASK_NOW),other if change else item),
                (r.choice(NAME_ASK),name)))
    return row


def sketch(r,a,j,x,place):
    tool,tip,move,trace,activity,home=SKILLS[j]
    encounter=r.choice((
        f"{a} the {j} had lost the {x} on the way to the {place}.",
        f"Nobody had seen the {x} since breakfast. {a}, the village {j}, was asked to help.",
        f"{a} was {article(j)}. One day a child arrived at the {home} looking for {article(x)}.",
        f"Who had taken the {x}? That was the question waiting for {a} the {j} at the {home}.",
        f"The {x} should have been on the table. {a} the {j} looked under it twice.",
        f'"I would give anything to have my {x} back," said a little boy to {a} the {j}.',
        f"A small girl interrupted {a} the {j} in the middle of {activity}. Her {x} was missing."))
    clue=r.choice((f"At the {place}, {a} noticed {trace}.",f"The first clue was {trace}.",
                   f"All anyone could find was {trace}.",f"There was {trace} by the {place}."))
    act=r.choice((f"Years at the {home} had taught {a} that {tip}. So the first thing to do was to {move}.",
                  f"{a} knew that {tip}. It was worth a try.",
                  f'"I have an idea," said {a}. "Let me {move}."',
                  f"It took {article(j)} to notice that. {a} decided to {move}."))
    result=r.choice((f"That was how {a} found the {x} behind a stack of empty crates.",
                     f"The trail led straight to the {x}, tucked into the pocket of a forgotten coat.",
                     f"At last a voice from under the stairs called, \"Is this the {x} you want?\"",
                     f'It worked. There was the {x}. "You can come out now," {a} told the giggling children.',
                     f"When the drawer finally opened, {a} could see the {x} inside.",
                     f"That led to a hidden box. The {x} was safe inside."))
    return " ".join([encounter,clue,act,result])


def working(r):
    a,j,x,y=choose(r)
    idea=r.choice((f"I have an idea for a story. {a} the {j} has {article(x)}.",
        f"I'm considering a tale about {a} the {j} with a lost {x}.",
        f"In our plan {a} works as {article(j)} and finds {article(x)}.",
        story_request(r,a,j,x,"short")))
    mode=r.choice(("write","write","switch","ready","interview","two","clarify","wait",
                   "switch","two","clarify","wait","two","fix","two","fix","job","craft","title","reason"))
    if mode=="write":
        row=[(story_request(r,a,j,x,"short"),sketch(r,a,j,x,r.choice(SITES)))]
        row+=further(r,a,j,x,y)
    elif mode=="two":
        text=r.choice((" Just say the job and then the item."," Give two words, occupation then object.",
                       " Two words, the trade followed by the thing."," Reply with just the job and object.",
                       " Give me just two words. Job, then object."," Only the job followed by the noun."))
        row=[(idea+text,j+" "+x)]
    elif mode=="clarify":
        text=r.choice((" Ask me which length I want first."," Start by asking how long I want it.",
                      " First ask whether it should be long or short."," Ask about length before beginning.",
                      " Don't start. Ask me to choose a length."," Ask me what length to make it."))
        answer=r.choice(("How long should it be?","Would you prefer a short story or a long one?",
                         "How long would you like the story to be?","What length do you have in mind?",
                         "Do you want it long or short?","Which length would you like?"))
        row=[(idea+text,answer)]
    elif mode=="switch":
        row=[(idea+" No writing yet. Just say OK.","OK")]+further(r,a,j,x,y)
    elif mode=="wait":
        row=[(idea+r.choice((" Just say wait for now."," Don't start. Say wait and nothing else.",
              " Reply only with wait."," Please type wait."," Don't begin yet. Answer with wait.")),"wait")]
    elif mode=="fix":
        row=[(idea+r.choice((f" Instead use the {y}. Name only the replacement.",
              f" Change that to the {y}. Only the new item, please.",
              f" Actually, make it {article(y)}. Just say the new thing.")),y)]
    elif mode=="job":
        row=[(idea+" "+r.choice(ASK_TRADE),j)]
    elif mode=="craft":
        work=SKILLS[j]
        row=[(idea+" How could the job help?",f"{a} could {work[2]}.")]
    elif mode=="title":
        row=[(idea+" Give just a title.",f"{a} and the Missing {x.title()}")]
    elif mode=="reason":
        row=[(idea+" What would a "+j+" know?",f"{a} would know that {SKILLS[j][1]}.")]
    elif mode=="interview":
        row=[(f"Ask me about {a}'s job before we plan the story.",f"What does {a} do for a living?"),
             (f"{a} is {article(j)}. Suggest an opening with a {x}.",sketch(r,a,j,x,r.choice(SITES)).split(". ")[0]+".")]
    else:
        row=[(idea+" Can we discuss this before we write it?",
              f"Of course. Why does the {x} matter to {a}?")]
    return mode,row,(a,j,x,y)


def amounts(r):
    while True:
        cap=r.choice((12,24,49,49,49))
        p,q=r.randint(1,cap),r.randint(1,cap)
        if not unseen(p,q):
            return p,q


def arithmetic(r):
    who=invented(r)
    kind=r.choice(("sum","sum","sum","minus","minus","copy","copy","first","wait","person","person","check"))
    u=r.choice(UNITS)
    a,b=amounts(r)
    last=r.choice((" Give digits only."," How many now? Just digits."," Give the new total in digits.",
                   " Answer with the number."," What is left? A number only."," How many in all? Only digits.",
                   " Tell me the total, just the number."," How many? Use digits."))
    if kind=="minus":
        a,b=max(a,b),min(a,b)
    begin=r.choice((f"{who} takes {a} {u}",f"{who} starts with {a} {u}",f"{who} has {a} {u}",
                    f"{who} collects {a} {u}",f"{who} keeps {a} {u}",f"{who} starts out with {a} {u}"))
    plus=r.choice((f"gets {b} more",f"receives {b} more {u}",f"finds another {b}",f"buys {b} {u}",
                   f"picks up {b} more",f"receives {b} extra",f"gains {b}",f"adds {b} {u}"))
    minus=r.choice((f"loses {b}",f"gives {b} away",f"gives a friend {b}",f"gives away {b} of them",
                    f"sells {b} {u}",f"drops {b}",f"hands out {b}"))
    event=minus if kind=="minus" else plus
    first=begin+r.choice((" and "," and then ",f". Then {who} ",f". {who} "))+event+"."
    ans=a+b
    if kind=="minus":
        ans=a-b
    if kind=="copy":
        last=r.choice((" Give the second number alone."," Only repeat the last number.",
                      " Tell me number two in digits."," Just copy the second number, no adding.",
                      " Give me the second number only."," What's the second number? Digits please."))
        ans=b
    if kind=="first":
        last=r.choice((" What is the first number? Only digits."," Give the initial amount, digits only.",
                      " Repeat only the first number."," Which number came first? Digits only."))
        ans=a
    if kind=="wait":
        last=r.choice((" No sums yet. Answer wait."," Don't solve it. Just say wait.",
                       " Now say wait only."," Don't answer yet. Reply with wait."))
        ans="wait"
    if kind=="check":
        yes=bool(r.randrange(2))
        last=f" Is the answer {a+b if yes else a+b+r.choice((-1,1,2))}? Yes or no."
        ans="yes" if yes else "no"
    if kind=="person":
        other=invented(r,who)
        c,d=amounts(r)
        first=r.choice((f"{who} has {a} and {other} has {c}. Then {who} gets {b} more and {other} gets {d} more.",
                      f"{who} has {a} {u} and gets {b} more. {other} has {c} {u} and gets {d} more."))
        selected=r.choice((who,other))
        last=r.choice((f" Total for {selected} only. Digits.",f" How many does {selected} have? Just digits.",
                       f" Count {selected}'s {u}. Only a number."))
        ans=a+b if selected==who else c+d
    return "count_"+kind,[(first+last,str(ans))],()


def role(r):
    a=invented(r)
    b=invented(r,a)
    c=invented(r,a+" "+b)
    x=r.choice(THINGS)
    setting=r.choice((f"{a} gave {b} the {x}. {c} was there.",
                      f"{a} handed {b} {article(x)} while {c} watched.",
                      f"{a} passed the {x} to {b}. {c} looked on.",
                      f"{c} saw {b} receive the {x} from {a}.",
                      f"{c} watched {a} hand the {x} to {b}.",
                      f"{b} took the {x} from {a}, and {c} saw it.",
                      f"{c} looked on as {a} passed {article(x)} to {b}.",
                      f"{a} gave the {x} away to {b}. The witness was {c}."))
    k=r.randrange(3)
    question=r.choice((("Who had it first?","Who gave it away?","Who let it go?",
                       "Who handed it over?","Who is the giver?","Who passed it on?"),
                       ("Who has it now?","Who got it?","Who holds it?","Who received it?",
                       "Who ended up with it?","Who took it?"),
                       ("Who saw it?","Who watched?","Who looked on?","Name the witness.",
                       "Who was watching?","Who was there but did not touch it?"))[k])
    end=r.choice((" A single name."," The name alone."," Just one name."," Only a name, please.",
                  " Give only the person's name."," Just a name."))
    return "role_"+str(k),[(setting+" "+question+end,(a,b,c)[k])],(a,b,c)


def discussion(r):
    a,j,x,y=choose(r)
    intro=r.choice((f"Can you help me with an idea for a story about {a}?",
                    f"Can we plan something about a {j} named {a}?",
                    f"I want a story about {a} the {j}. Can we talk it over first?"))
    open_=r.choice((f"Sure. What do you want {a} to find?",f"Of course. What should {a} be looking for?",
                    "Yes. What's missing?","What should our main character find?"))
    row=[(intro,open_)]
    reveal=r.choice((f"{article(x).capitalize()}. {a} is {article(j)}.",f"It is {article(x)}. {a} works as {article(j)}.",
                    f"{a} the {j} should find {article(x)}."))
    tool,tip,move,trace,activity,home=SKILLS[j]
    row.append((reveal+" How might that job help?",r.choice((f"{a} could {move}.",
             f"As {article(j)}, {a} would know that {tip}.",f"What if {a} found {trace}?"))))
    if r.randrange(2):
        change=bool(r.randrange(2))
        row.append(acknowledgement(r,y,change))
        x=y if change else x
    row.append((r.choice(("Good. Give me a short version.","Now tell me the short story.",
                          "Try a short draft now.","Write that as a short tale.")),sketch(r,a,j,x,r.choice(SITES))))
    row.append(query(r,a,x))
    return "discuss",row,(a,j,x,y)
