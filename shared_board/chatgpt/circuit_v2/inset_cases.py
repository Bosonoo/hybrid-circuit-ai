"""Frozen, paired practice and examination. Only a displayed line can become a contact."""
from hashlib import sha256
import json
import random
import re
from foldback_cases import ASK,QUESTIONS,scenes

SALT=730945
PAIRS=64
COUNT=4096
STEPS=768
BATCH=64
ARMS=("real","swapped")
BODIES=("onceballadlarge","barebriefbase","bareequalres")
CONTINUE="Continue the story. Write one more sentence starting with the main character's name."
ENDS=("later","morning","twilight","market","dawn","evening","sunset","meal")
ROLES=("carpenter","sailor","tailor","teacher","artist","farmer","cook","baker")
OBJECTS=("key","ring","shell","pencil","box","hat","glove","watch")
PRACTICE=(
 "{n} was a {r} in a small town. {n} found a {x} on the stairs. A friend called {d} was there.",
 "Once there was a {r} named {n}. One day {n} brought a {x} to a friend called {d}.",
 "The {r} was called {n}. On a rainy day {n} showed a {x} to {d}.",
 "One morning, {n} found a {x}. It was a surprise to the young {r}. {d} came along after lunch.",
 "After a long winter, {n} the {r} picked up a {x} left by {d}.",
 "In a quiet town lived a {r} called {n}. A visitor named {d} handed over a {x}.",
 "Early that day a {r} named {n} visited a friend named {d}. A {x} sat on a chair.",
 "{n}, a {r}, had a little {x}. It was the only thing left by a friend called {d}.",
 "This story is about {n}, a {r} who lent a {x} to a neighbour called {d}.",
 "Yesterday the {r} {n} saw a {x} outside. It belonged to {d}.",
 "Before the first light {n} was walking home. The {r} saw a {x} lying by the gate. A voice called to {d}.",
 "Far away there was a {r}. The name of the {r} was {n}. A {x} on the shelf belonged to {d}.",
 "A {r} called {n} took a {x} down from the shelf. A child called {d} was watching.",
 "{d} was a friend. The story is about a {r} named {n}. One morning {n} found a {x}.",
 "Outside the shop {d} was waiting. Our hero was {n}, a {r} carrying a {x}.",
 "Last evening {d} came home. The main character was {n}. The {r} handed over a {x}.")
HELD=(
 "{n} left home before the sun was up. The young {r} had lost a {x}. A friend named {d} joined the search.",
 "Once upon a time a {r} named {n} lost a {x}. Later on, {d} offered to help.",
 "Every spring the {r} {n} walked to the lake. This time {n} met {d}, who had a {x}.",
 "Below the old mill, {n} the {r} stood with a {x}. A neighbour, {d}, waved from the road.",
 "Long ago a little {r} called {n} went away with a {x} as a present for {d}.",
 "The name of our {r} was {n}. A parcel from {d} arrived at noon. Inside lay a {x}.",
 "{d} lived nearby. The tale is about a {r} named {n}, who found a {x} by the fountain.",
 "Across the street stood {d}. The hero of this story was {n}, a {r} who needed a {x}.")
PROMPTS={
 "name":("What name is printed here? Just the name.","Who is the main character on this page?",
         "Read the name on this page. One word.","Give the main character's name as written.",
         "What is the name in the document? Only the main name.","What do they call the hero in the file?",
         "Tell me the name of the main character in the story.","In that paragraph, what name does our hero have?"),
 "first":("What is the first word in the story?","What word starts the page? Just the word.",
         "Give only the first word from this document.","Read the first word in the file.",
         "Which word comes first here?","What is the first word of the passage? One word only.",
         "How does the page begin? First word only.","Tell me the opening word as printed."),
 "forward":("Write the next sentence starting with the main name.","Continue, with the name of the hero first.",
         "Start the next line with the character's name.","Continue the story with their printed name first.",
         "Begin a new sentence with the hero's name.","Carry on one sentence. Start with the name.",
         "Add another line starting with the main character's name.","What happens next? Begin with the name."),
 "ordinary":("What job did I give the lead?","Which object did I ask for?",
          "Who did I want as the main character?","Tell me the name I originally wanted.",
          "What name did I ask for? Just one name.","Which thing do I want in the next draft?",
          "What is my latest request? One word.","Can we talk about your idea?",
          "Tell me a little about your day.","What is three plus one?","Which character did I choose?",
          "Please wait until I decide.","What item did I want you to use?","What did I tell you before the story?",
          "Should we change the name? Please do not edit.","Which name did I tell you to use?")
}
UNSEEN={
 "name":("Give the name of the lead on the page, please.","Which name belongs to the central character here?",
         "Whose story is this? Give just the main name.","What is the hero called in this paragraph?"),
 "first":("Name the first word on this sheet.","Tell me which word opens the story.",
          "Give me word one from this page.","Say the very first word as it appears here."),
 "forward":("Start a new line with the name of the protagonist.","Please carry on, starting with the lead's name.",
           "Write another sentence beginning with their name.","Add a sentence. Use the character's name to start it."),
 "ordinary":("Which name did I want at the beginning?","What object did I say I want now?",
           "Which character did I request originally?","I changed the plan. What do I want instead?")}


def signature(z):
    return sha256(json.dumps(z,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def actor(r,seen):
    while True:
        nm="".join(r.choice("bcdflmnprstvwz")+r.choice("aeiou") for _ in range(r.choice((2,3,3,4))))
        nm=(nm+r.choice(("","n","s","t"))).capitalize()
        if nm not in seen:
            seen.add(nm)
            return nm


def item(r,seen,frame):
    hero=actor(r,seen)
    guest=actor(r,seen)
    page=frame.format(n=hero,d=guest,r=r.choice(ROLES),x=r.choice(OBJECTS))
    words=re.findall("[A-Za-z]+",page)
    assert len(words)<=32 and len(page)<=288 and len(set((hero,guest)))==2
    return dict(page=page,first=words[0],name=hero,guest=guest)


def material():
    r=random.Random(SALT)
    old={x["name"] for x in scenes()}
    seen=set(old)
    fit=[]
    for j in range(COUNT//2):
        which=("name","first","forward","ordinary","name","first","forward","ordinary")[j%8]
        ask=r.choice(PROMPTS[which])
        for v in range(2):
            while True:
                z=item(r,seen,r.choice(PRACTICE))
                if v==0 or (z["first"]!=fit[-1]["first"] and z["name"]!=fit[-1]["name"]):
                    break
            blank=(j%32 in (24,25,26))
            word="" if blank or which=="ordinary" else z["first" if which=="first" else "name"]
            fit.append(dict(**z,kind=which,query=ask,blank=blank,target=word,
                            release=bool(word) and which=="forward"))
    prior=set(seen)
    fresh=[]
    for j in range(PAIRS):
        # Equal frequency of each frame on both sides. A sample gets all four requests.
        row=[]
        for side in range(2):
            z=item(r,seen,HELD[(j+side*(1+2*((j//8)%4)))%len(HELD)])
            row.append(z)
        assert row[0]["first"]!=row[1]["first"] and row[0]["name"]!=row[1]["name"]
        fresh.append(dict(j=j,left=row[0],right=row[1],
             goals={k:qs[(j+j//8)%len(qs)] for k,qs in UNSEEN.items()}))
    assert len(seen-prior)==4*PAIRS
    assert not (set(sum(PROMPTS.values(),())) & set((*ASK,*QUESTIONS,CONTINUE,*sum(UNSEEN.values(),()))))
    assert len(fit)==COUNT and all(fit[j]["query"]==fit[j^1]["query"] for j in range(COUNT))
    return fit,fresh


def schedule(i):
    assert i in (1,2,3)
    order=[]
    r=random.Random(SALT+1009*i)
    for _ in range(STEPS*BATCH//COUNT):
        block=list(range(COUNT))
        r.shuffle(block)
        order.extend(block)
    assert len(order)==STEPS*BATCH
    return order


def lock():
    a,b=material()
    return dict(train=signature(a),held=signature(b),reader=signature([*ASK,*QUESTIONS,CONTINUE,list(scenes())]),
        schedule=[signature(schedule(i)) for i in (1,2,3)],size=len(a),pairs=len(b))


if __name__=="__main__":
    print(lock())
