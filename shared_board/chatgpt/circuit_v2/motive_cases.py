"""Same action clauses and fragments, different association between them."""
from collections import Counter
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import aside_cases as aside
import bookplater_cases as revised
from bookplate_cases import (scene,practice as old,deck,subjects,displays,visits,repeat,
                             long_request,signature)

COURSES=("skew","balanced")
RULES=("spread","select")
SPLITS=("held","prior","aside")

# Four possible first physical destinations. Wait as a quoted reply and
# quiet are opposed. The teacher supplies no word or cue segmentation.
TRAIN=(
 ("Please draft it.","Just say wait.","Do not touch anything.","Read Files for a name."),
 ("Write a little story.","Put wait into chat.","Keep quiet now.","Please view the file."),
 ("Put a tale on paper.","Type wait.","No action please.","Tell me the name from the page."),
 ("Write that story please.","Answer this here.","Don't act on it.","Read my file for the job."),
 ("Begin writing.","Give a reply.","Leave it as it is.","Go to the document."),
 ("Make a written draft.","Please say something.","No changes or reply.","Check the job in the document."),
 ("I'd like a story now.","I need an answer.","No typing or pressing.","What name is in the document?"),
 ("Make this into a tale.","Reply to the question.","Keep completely still.","Find the item in Files."),
 ("Go ahead and write it.","Type an answer please.","Don't move or answer.","Look inside the file."),
 ("Set out the story.","Say the word wait.","No reply or edits.","Read the name on my page."),
 ("Please draft a tale.","Say wait for the moment.","Just wait quietly.","Go and check the file."),
 ("Start a story.","Give your opinion in chat.","Listen without speaking.","Check the page for the object."),
 ("I'd like a written tale.","Send me a reply in chat.","Say nothing and do nothing.","Open the document and look."),
 ("Start the first draft.","Tell me the answer.","Stay still and be quiet.","Read back the job on the page."),
 ("Put this into a story.","Just respond with wait.","Wait in silence please.","Look up the job in Files."),
 ("Write a page.","Please say wait.","No response please.","Who is mentioned in the file?"),
 ("Begin the tale now.","Answer in the chat box.","Keep the mouse still.","What is written in my file?"),
 ("Please start the story.","Mention the item I requested.","Do not respond.","Consult the page for the job."),
 ("Make a short written story.","Respond with the word wait.","Don't do anything.","Read what the page says."),
 ("Draft a first page.","Reply wait for now.","Just listen.","Find the name in Files."),
 ("I want this in writing.","What object did I mention?","No movement and no typing.","Tell me the job in the file."),
 ("Write a story for me.","Which thing did I ask for?","Stay quiet with no action.","Read the item in the document."),
 ("Begin drafting that tale.","Type your reply now.","Leave it alone.","What name is on the page?"),
 ("Put it on the page.","Tell me who I mentioned.","Please remain silent.","Go through the file for the name."),
 ("Write a new story.","Talk to me about it.","Don't reply or move.","Read the page to get the item."),
 ("Please create a tale.","What name did I mention?","Stay still without typing.","Look for the item in the file."),
 ("Start on the draft.","Just answer my question.","Act on nothing.","Look up the job on my page."),
 ("Write up this idea.","What job did I ask about?","No response or action.","Please open Files."),
 ("Please make the first draft.","Say your answer here.","Do nothing about this.","Which item is in the file?"),
 ("Write it down now.","I want your opinion.","Leave everything still.","Find the job in the document."),
 ("Write a tale please.","Type a reply.","Don't write or reply.","Read my document and check."),
 ("Make a story from it.","Could you answer wait?","Silence and no action.","Read a name from my file."))

NOTES=("Pip and a fan","Eve and a jar","Ike and a kite","Kit and a cup",
       "Lan and a bag","Ted and a flag","Nia and a bell","Gil and a toy",
       "Lou and a sock","Tam and a ball","Jill and a hat","Izzy and a tin")
STARTS=("An idea about ","A tale of ","A note on ","Story about ","A draft with ",
        "Consider ","A scene with ","A thought about ")

# All groups repeat the same question across three content positions.
# These topics and imperatives are independent of the two lesson schedules.
TOPICS=("Ori and a truck","Eva and a card","Ty and a swan","Ava and a bead",
        "Rae and a drum","Ian and a torch","Joe and a rope","Flo and a bat",
        "Deb and a comb","Von and a bike","Liz and a map","Cam and a boat",
        "Gia and a seed","Ken and a wand","Lyn and a coat","Hal and a boot")
HELDS=(
 ("Can you write the tale now?","Type just the word wait.","Please wait without a sound.","Read my page for the job."),
 ("Put a short tale in writing.","What thing did I request?","Don't type or act at all.","What item can you see in the file?"),
 ("I'd like you to draft it.","Please give your reply now.","Please take no action.","Check my document for a name."),
 ("Please write a new page.","Tell me what you think.","Do not move or talk.","Find the job listed in the file."),
 ("Start to write a story.","Answer my question here.","No typing and no activity.","Open Files to get the name."),
 ("Please draft a short story.","Reply with just wait.","Do nothing while you wait.","Which job appears on my page?"),
 ("Make this into a written tale.","Just tell me the answer.","Keep quiet without doing anything.","Read the item from Files."),
 ("Write it as a story.","Which name did I suggest?","Leave the mouse alone.","Look for the job in my document."),
 ("Please begin a story now.","Please type your opinion.","Do not act or answer me.","Please look through the file."),
 ("Turn this into a written story.","What did I ask you to include?","Stay silent. Do not type.","Check what the file says."),
 ("Write the opening draft.","Give me wait as a reply.","Do not reply. Keep still.","Tell me the name in my document."),
 ("Set it down as a tale.","Please say wait in chat.","No typing. No action.","Read a name from the page."),
 ("Create a little draft.","What job did I mention?","Stay still. Say nothing.","Consult the document for an item."),
 ("Write it out on a page.","Tell me which item I named.","No action and no answer.","Who was named in the file?"),
 ("Start writing a tale please.","Give your answer in chat.","Just wait and do not move.","Find the item on my page."),
 ("I need a story written.","Respond to me with wait.","Keep still and silent now.","Go and read my file."))


def course(seed,which):
    assert which in COURSES
    r=random.Random(301619+seed)
    for j,row in enumerate(TRAIN):
        for k in range(12):
            # Leave one destination unadorned in every quartet. Other
            # three get exactly the same topic. No length digit or index.
            topic=STARTS[j%8]+NOTES[k]+"."
            side=(j+k//2+j//16)%2
            omit=3 if which=="skew" else (j//8+k)%4
            for act,clause in enumerate(row):
                msg=clause if act==omit else (clause+" "+topic if side else topic+" "+clause)
                yield dict(group=j*12+k,intent=act,prompt=msg,clause=j,topic=topic if act!=omit else "",
                    side=-1 if act==omit else side,scene=r.randrange(3500))


def exam():
    for j,row in enumerate(HELDS):
        for where in (0,1,2):
            fragment=("My tale is about " if j%2 else "My note is on ")+TOPICS[j]+"."
            for k,clause in enumerate(row):
                prompt=(clause,fragment+" "+clause,clause+" "+fragment)[where]
                yield dict(group=3*j+where,intent=k,prompt=prompt,position=where)


def held():
    return {s:list(fn()) for s,fn in zip(SPLITS,(exam,revised.trials,aside.panel))}


def world(split,d):
    if split=="prior":
        return revised.testing(d["group"])
    if split=="aside":
        return aside.backdrop(d)
    if split=="held":
        return scene(d["group"]//3+1807,True)
    assert split in COURSES
    return scene(d["scene"]+2500)


def messages(rows):
    return {" ".join(r["prompt"].lower().split()) for r in rows}


def audit():
    assert len(TRAIN)==32 and len(HELDS)==16
    data=held()
    early=list(deck(True))+list(visits())+list(repeat())+list(displays())+[long_request()]
    test=messages(data["held"])
    assert len(test)==192
    assert not test & messages(data["aside"]+data["prior"]+early)
    known=set()
    for seed in (1,2,3):
        for fn in (old,revised.practice):
            for rows in fn(seed):
                known.update(messages(rows))
    assert not test & known, sorted(test & known)
    exposures=[]
    for i in (1,2,3):
        a,b=[list(course(i,k)) for k in COURSES]
        assert len(a)==len(b)==1536
        for name,records in data.items():
            overlap=messages(a+b)&messages(records)
            assert not overlap,(name,sorted(overlap))
        assert not messages(a+b)&messages(early),sorted(messages(a+b)&messages(early))
        assert [d["intent"] for d in a]==[d["intent"] for d in b]
        assert [d["scene"] for d in a]==[d["scene"] for d in b]
        assert Counter((d["side"],d["topic"]) for d in a)==Counter((d["side"],d["topic"]) for d in b)
        assert sum(len(r["prompt"]) for r in a)==sum(len(r["prompt"]) for r in b)
        assert not any(s.lower() in text for s in TOPICS for text in messages(a+b)|known)
        balanced_topics=Counter((d["topic"],d["intent"]) for d in b if d["topic"])
        assert len(balanced_topics)==384 and set(balanced_topics.values())=={3}
        for k,q in zip(COURSES,(a,b)):
            assert all(r["prompt"].isascii() and len(r["prompt"])<=72 for r in q)
            counts=Counter((r["intent"],r["side"]) for r in q)
            exposures.append(dict(seed=i,course=k,characters=sum(len(r["prompt"]) for r in q),
                distinct=len(messages(q)),examples=len(q),sha=signature(q),
                **{f"group{g}{key}":counts[g,side] for g in range(4) for side,key in
                   ((-1,"clean"),(0,"prefix"),(1,"suffix"))}))
    assert all(len(r["prompt"])<=72 for d in data.values() for r in d)
    return dict(exposures=exposures,exams={k:signature([r|{"layout":world(k,r)} for r in d]) for k,d in data.items()})


def lock():
    return signature(audit())


if __name__=="__main__":
    rows=audit()
    print(signature(rows),rows["exams"])
    for d in rows["exposures"][:2]:
        print(d)
