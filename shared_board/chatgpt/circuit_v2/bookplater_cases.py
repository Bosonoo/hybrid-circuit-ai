"""BOOKPLATER. Change only the text of 768 ordinary practice prompts."""
from pathlib import Path
from collections import Counter
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookplate_cases import (practice as earlier,lock as prior_lock,signature,scene,deck,
    PEOPLE,TRADES,THINGS,CAST,visits,repeat,displays,long_request,WIDTH)


TOPICS=("Lo the cook with a lamp","Bai the pilot and a hat","Jan the tailor with a gem",
        "Tob the miner and a box","Joy the nurse with a kite","Bo the artist and a cup",
        "Tim the coach with a boat","Tia the rider and a chair","Lin the poet with a coin",
        "Sue the guard and a drum","Gil the clerk with a bag","Mo the hunter and a scarf",
        "Huw the singer with a pen","Pia the smith and a star","Lee the driver with a doll",
        "Ali the mayor and a book")

SET=(
 ("My idea is {}. Write the story.",
  "My idea is {}. Answer wait.",
  "My idea is {}. No answer or action."),
 ("A draft about {}. Write it now.",
  "A draft about {}. Say wait now.",
  "A draft about {}. Stay silent now."),
 ("Please make a story with {}.",
  "Please just type wait. Story with {}.",
  "Please don't type. Story with {}."),
 ("Do write a tale. {}.",
  "Do reply wait. {}.",
  "Do nothing. {}."),
 ("Story about {}. Start writing now.",
  "Story about {}. For now just reply wait.",
  "Story about {}. For now stay still."),
 ("Draft my idea on a page. {}.",
  "Reply with wait for my idea. {}.",
  "No reply to my idea please. {}."),
 ("{}. I'd like you to write the story.",
  "{}. I'd like just the word wait.",
  "{}. I'd like no edits or replies."),
 ("A new idea. {}. Put it in writing.",
  "A new idea. {}. Put wait in chat.",
  "A new idea. {}. Wait in silence."),
 ("Write about {} in the editor.",
  "What item did I mention? {}.",
  "Don't move or type. {}."),
 ("Tell a written story of {}.",
  "What was the object in my request? {}.",
  "Keep this to yourself. {}."),
 ("{}. Do the writing now.",
  "{}. Which name did I ask for?",
  "{}. No words or moves now."),
 ("Put {} in a new story draft.",
  "Which job did I put in the story idea? {}.",
  "Don't answer or open anything. {}."),
 ("I asked for {}. Start that tale.",
  "I asked for {}. What was the item?",
  "I asked for {}. Do nothing yet."),
 ("Please turn {} into a story.",
  "Just answer with the thing I asked for. {}.",
  "Just listen without a reply. {}."),
 ("{}. I want the story written now.",
  "{}. Remind me what I asked you to include.",
  "{}. Remain still and quiet."),
 ("Draft a little story for {}.",
  "What object was in the story request? {}.",
  "Leave everything alone. {}."))

SUBJECTS=("Kel and a tent","Amil and a flute","Jeb and a sled",
          "Lyn and a brush","Cora and a drum","Janis and a drum")
NEW=(
 ("An idea about {}. Start writing a page.",
  "An idea about {}. For now answer wait.",
  "An idea about {}. Wait without a reply.",
  "An idea about {}. Read the file for the name."),
 ("{}. Put the tale on a new page.",
  "{}. Put only wait in the chat.",
  "{}. Keep quiet without writing.",
  "{}. Open Files and check the name."),
 ("My story is about {}. Write a first draft.",
  "My story is about {}. Which thing did I mention?",
  "My story is about {}. No action or reply.",
  "My story is about {}. What name is in my file?"),
 ("I want a written tale about {}.",
  "I want your opinion about {}.",
  "I want silence about {}.",
  "I want the item listed in the file about {}."),
 ("A story with {}. Begin a draft.",
  "A story with {}. Just the name I mentioned please.",
  "A story with {}. Stay quiet without making edits.",
  "A story with {}. Check the document for the object."),
 ("Write a small scene for {}.",
  "Say the word wait before we work on {}.",
  "Wait quietly before we work on {}.",
  "Find the job on the page about {}."),
 ("{}. First create the written story.",
  "{}. Which name was in that idea?",
  "{}. Please stay silent and leave it alone.",
  "{}. Look up the name in the document."),
 ("Please write down a tale of {}.",
  "Please say wait while I think about {}.",
  "Please stay still while I think about {}.",
  "Please read the file for the job in {}."))


def practice(seed):
    old,files=earlier(seed)
    def change(d):
        n=d["group"]
        if n%2:
            return d
        i=n//2
        return dict(d,prompt=SET[i//16][d["intent"]].format(TOPICS[i%16]))
    return list(map(change,old)),files


def trials():
    for j,row in enumerate(NEW):
        for i,subject in enumerate(SUBJECTS):
            for k,form in enumerate(row):
                yield dict(group=j*len(SUBJECTS)+i,intent=k,prompt=form.format(subject))


def testing(i):
    return scene(i+611,True)


def norm(rows):
    return {" ".join(a["prompt"].lower().split()) for a in rows}


def audit():
    old=prior_lock()
    test=list(trials())
    other=[*deck(True),*visits(),*repeat(),*displays(),long_request()]
    assert len(test)==len(norm(test))==192 and not norm(test)&norm(other)
    assert Counter(t["intent"] for t in test)=={k:48 for k in range(4)}
    reserved=set(w.lower() for w in PEOPLE+TRADES+THINGS+[x[0] for x in CAST])
    blocks=[]
    for i in (1,2,3):
        a,b=earlier(i)
        new,files=practice(i)
        changed=sum(x!=y for x,y in zip(a,new,strict=True))
        assert files==b and changed==768
        assert len(norm(new))==1536
        assert not norm(new+files)&norm(test+other)
        assert not norm(test)&norm(a+b)
        training=" ".join(d["prompt"].lower() for d in new)
        assert not reserved.intersection(re.findall("[a-z]+",training))
        assert all((q["group"],q["intent"])==(p["group"],p["intent"]) for q,p in zip(a,new,strict=True))
        assert all(0<len(q["prompt"])<=WIDTH and q["prompt"].isascii() and q["prompt"].isprintable()
                   for q in new+files+test)
        blocks.append(dict(seed=i,changed=changed,original=signature((a,b)),update=signature((new,files)),
              documents=signature(files),previous=sum(len(q["prompt"]) for q in a),
              current=sum(len(q["prompt"]) for q in new)))
    return dict(prior=old,course=blocks,exam=signature((test,[testing(i) for i in range(48)])))


def lock():
    return signature(audit())


if __name__=="__main__":
    print(audit(),lock())
