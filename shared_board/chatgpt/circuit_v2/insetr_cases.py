"""INSETR. Matched alterations to practice, independent examination stories and cues."""
import re
import random
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inset_cases import (BODIES,material,actor,item,schedule,signature,lock,QUESTIONS,CONTINUE,ASK,
             PROMPTS,UNSEEN,PRACTICE,HELD,PAIRS,COUNT,SALT,STEPS,BATCH)

RSEED=862749
BOTH=("mixed","exchanged")
CONDITIONS=("old","queries","stories",*BOTH)
FIT=CONDITIONS[1:]
MORE={
"name":(
 "What does the text call the main person? Only their name.",
 "Read the paper and tell me the name there in one word.",
 "Who appears as the story's hero on this leaf?",
 "On that sheet, which name belongs to the main person?",
 "Please find the lead name and answer with only that.",
 "Tell me what the leading character is called on that page.",
 "Read this tale. Who is in the main part?",
 "Give me only the lead character's name from the document.",
 "Who is the central figure here? Just give the name.",
 "Whose adventure is on the paper? Name only.",
 "Give me the name the author used in this paragraph.",
 "Whose name starts this adventure? Answer with the name.",
 "Which character is the central one? Answer with a single name.",
 "Which person has the main role in that text?",
 "Look at the manuscript. Name its hero.",
 "According to the writing alone, what is our main character called?"),
"ordinary":(
 "I asked you to put a name on the page. What was my choice?",
 "What do I want the lead to be named?",
 "Tell me the character I requested for that draft.",
 "Which name was my suggestion for the central character?",
 "Who did I mention when I told you what to write?",
 "What is my preferred title for this story?",
 "Whose name did I give you for the story?",
 "Read my instructions, not the draft. What name did I specify?",
 "Which object did I choose for the hero?",
 "Who did I ask you to use for the main character?",
 "What did I suggest before you began?",
 "Which name have I requested, regardless of the text?",
 "Remind me what I told you to put on the paper.",
 "Do you remember the name I supplied?",
 "Have I decided on the ending yet?",
 "Hold off on writing or reading the document."),
"forward":(
 "Write a sentence, starting with the name in this text.",
 "Go on with the story. Put the character's name at the front.",
 "Write one more line starting with the person you see on this sheet.",
 "Continue and put the name of your main character first.",
 "I want the next sentence beginning with the hero's name.",
 "Please carry on from here and begin with their name.",
 "Use the central figure's name to start your next sentence.",
 "Carry on. Start the sentence with the name we see here.",
 "Give another sentence with the name of the lead up front.",
 "In a new sentence begin with the name of this character.",
 "Tell the next part, opening on the name in the file.",
 "Start with their written name and give me the next sentence.",
 "Start the next bit with that main name.",
 "I need a sentence starting with the name on this page.",
 "Begin with your protagonist's name when writing the next line.",
 "Add one line. Use your hero's name to open it."),
"first":(
 "Only the initial word in this text, please.",
 "Name the first word in this paragraph.",
 "Read from the top. Which word is at the start?",
 "What does that passage begin with? Just its first word.",
 "Say word number one in this document.",
 "What single word did the writer use first?",
 "Find the word that opens this tale. Only that word.",
 "Give me the word at the very beginning of this file.",
 "At the head of the story, what word appears first?",
 "Just the opening word in the draft.",
 "Which word was written first on this leaf?",
 "What is printed in the first word position?",
 "Can I have the first word from the manuscript?",
 "Which is the first word from that story?",
 "Identify only word one of the paragraph.",
 "Read the very first word that is on this paper.")}
FRESH={
"name":("Name the hero in the writing in front of you.",
        "What would you call the main character from the words on that sheet?",
        "Whom is this document about? Answer with only their name.",
        "What name did the writer give the lead in this story?"),
"ordinary":("Which hero did I ask to go into the writing?",
        "What did I tell you to call the main character on that sheet?",
        "Whom did I say this document should be about? Just their name.",
        "What name did I give you for the lead in this story?"),
"forward":("Add a line about what came next. Begin with that person's name.",
         "Take the story ahead in a sentence that opens with the name on the sheet.",
         "I'd like one more sentence. Lead with the main character's name.",
         "Carry this tale forward. The first word should be your hero's name."),
"first":("Which word opens the text on this leaf?",
        "What is the starting word of this piece of writing?",
        "Read off the single word at the start of the page.",
        "What word came first when the writer began?")}

OPEN=(
 "{n} the {r} went to the station.",
 "{n} was crossing the river to deliver a {x}.",
 "{n} knew everyone in the village.",
 "{n} sat down on the step beside a {x}.",
 "{n}, our {r}, once dreamed of a {x}.",
 "{n} saw {d} near the big tree.",
 "{n} the village {r} had been away for a week.",
 "{n} met a visitor named {d}.",
 "{n} picked up a {x} before leaving for work.",
 "Long ago our hero {n} took a walk.",
 "There once lived a {r} by the name of {n}.",
 "Every afternoon {n} went down to the sea.",
 "Our main character {n} was a careful {r}.",
 "It all began with a {r} named {n}.",
 "Near the river a young {r} called {n} was fast asleep.",
 "Once upon a time the {r} {n} had a friend named {d}.",
 "For {d}, life seemed simple. Our story follows {n}.",
 "{d} watched the sunrise. The hero, {n}, woke up late.",
 "This village had many people like {d}. Our hero's name was {n}.",
 "{d} waited at the gate for our main character {n}.")
BODY=(
 "That was a long time ago.", "The leaves were red.", "One bird sang.",
 "A shadow fell across the room.", "There was music nearby.", "It seemed very quiet.",
 "Could this be a clue?", "Everything changed then.", "It was almost dark.",
 "The town was still.", "All the lights went out.", "A child ran past.",
 "Soon the shop was empty.", "Nothing seemed unusual.", "Was the door open?",
 "For once it felt right.", "Then the sun appeared.", "Where was that little thing?")
TAIL=(
 "That was when {d} found the {x}.","A friend called {d} later came to the door.",
 "At last {n} knew what to do.","Another {r} asked about it.",
 "A stranger called {d} smiled.","By sunset {n} had an idea.",
 "At school {d} drew a picture.","Then {n} picked up the {x}.",
 "Somewhere {d} was laughing.", "Later everyone saw the {x}.")
BLIND=(
 "{n} the old {r} shook the rain from a cloak. Were the children still here? One visitor named {d} offered to find the {x}.",
 "{n} stopped to listen. The street was quiet at last. A neighbour named {d} pointed to a {x} on the wall.",
 "Every day before noon the {r} named {n} bought milk. Then one morning a curious {x} arrived instead. It belonged to {d}.",
 "At the edge of a forest lived an unhappy {r} called {n}. A few doors down, {d} was polishing a {x}.",
 "Our tale begins with {n}, a local {r}. Some days were easier than others. At noon {d} came to borrow a {x}.",
 "{d} jumped at the noise. Our main character, the {r} called {n}, turned around and found a {x} on the floor.",
 "Before sunrise {d} awoke. The hero here is a {r} named {n}. The mystery of the {x} would start at noon.",
 "Once there lived two friends. Our story follows {n} the {r}. A small {x} fell from a shelf while the other friend {d} was away.")


def change_page(sample,r):
    for _ in range(64):
        intro=r.choice(OPEN)
        fill=r.sample(BODY,3)
        tail=r.choice(TAIL)
        form=" ".join((intro,fill[0],tail,*fill[1:])) if r.randrange(2) else " ".join((intro,*fill[:2],tail,fill[2]))
        from inset_cases import ROLES,OBJECTS
        page=form.format(n=sample["name"],d=sample["guest"],r=r.choice(ROLES),x=r.choice(OBJECTS))
        terms=re.findall("[a-zA-Z]+",page)
        if len(terms)<=32 and len(page)<=288:
            return dict(sample,page=page,first=terms[0])
    raise RuntimeError("layout")


def editions():
    train,dev=material()
    held={z["name"] for z in train}|{z["guest"] for z in train}
    from inset_cases import scenes
    held.update(x["name"] for x in scenes())
    for z in dev:
        held.update(z[k][v] for k in ("left","right") for v in ("name","guest"))
    def flat(d):
        return set(sum(d.values(),()))
    assert all(len(v)==16 for v in MORE.values())
    assert len(flat(MORE))==64
    assert not flat(MORE)&(flat(PROMPTS)|flat(UNSEEN)|flat(FRESH)|set((*ASK,*QUESTIONS,CONTINUE)))
    assert not flat(FRESH)&(flat(PROMPTS)|flat(UNSEEN)|set((*ASK,*QUESTIONS,CONTINUE)))
    assert not set(BLIND)&set(PRACTICE+HELD+OPEN)
    r=random.Random(RSEED)
    p=random.Random(RSEED+101)
    q=random.Random(RSEED+202)
    alt=[]
    mixed=[]
    prompts=[]
    for j in range(0,len(train),2):
        old=train[j:j+2]
        # Independently assign views and questions to complete pairs.
        ask=q.choice(MORE[old[0]["kind"]]) if q.randrange(4) else old[0]["query"]
        pages=old
        if p.randrange(4):
            while True:
                a,b=[change_page(x,r) for x in old]
                if a["first"]!=b["first"]:
                    pages=(a,b)
                    break
        for x,y in zip(old,pages,strict=True):
            if y["kind"]=="first" and not y["blank"]:
                y=dict(y,target=y["first"])
            assert x["name"]==y["name"] and x["guest"]==y["guest"]
            assert x["kind"]==y["kind"] and x["release"]==y["release"]
            prompts.append(dict(x,query=ask))
            alt.append(y)
            mixed.append(dict(y,query=ask))
    assert len(mixed)==COUNT
    out=[]
    rnd=random.Random(RSEED+401)
    for j in range(PAIRS):
        a=item(rnd,held,BLIND[j%8])
        b=item(rnd,held,BLIND[(j+1+2*((j//8)%4))%8])
        assert a["first"]!=b["first"]
        out.append(dict(j=j,left=a,right=b,
            goals={k:v[(j+j//8)%4] for k,v in FRESH.items()}))
    return {"old":train,"queries":prompts,"stories":alt,"mixed":mixed,"exchanged":mixed},dev,out


def seals():
    rows,dev,fresh=editions()
    return dict(parent=signature(lock()),training={k:signature(d) for k,d in rows.items()},
          earlier=signature(dev),later=signature(fresh),panel=signature(FRESH),
          changes=sum(z["query"]!=x["query"] for z,x in zip(rows["old"],rows["queries"],strict=True)),
          new_pages=sum(z["page"]!=x["page"] for z,x in zip(rows["old"],rows["stories"],strict=True)))


if __name__=="__main__":
    locks=seals()
    print(locks,signature(locks))
