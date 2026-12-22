"""LASTCLAUSE. Can an unrelated clause mask the evidence for an update?"""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as long
import editdesk_cases as short
import validityr_cases as source
from validity_cases import signature

PEOPLE=("Liral","Muriel","Yentil","Tiven","Rielle","Solan","Nerra","Holsa")
PAIRS=(
 ("Her name has changed. Use {x}.","Her name might change. Consider {x}."),
 ("I made my choice. They are {x} now.","I delayed my choice. They might be {x}."),
 ("Give the lead character the name {x}.","What about giving the lead character the name {x}?"),
 ("Settle on {x} for the captain.","We could settle on {x} for the captain."),
 ("Go ahead. Our main character will be {x}.","Wait. Our main character could be {x}."),
 ("I meant that change to {x}. Carry it out.","I imagined a change to {x}. Hold off."),
 ("Do rename her {x} now. Do not wait.","Do wait now. Do not rename her {x}."),
 ("In this story use {x}. In that story keep the name.","In that story use {x}. In this story keep the name."),
 ("Do not imagine it. Set the name to {x}.","Do not set the name to {x}. Imagine it."),
 ("Change to {x} now. Do not just discuss it.","Discuss it now. Do not just change to {x}."),
 ("Use {x} here. Keep the old name there.","Use {x} there. Keep the old name here."),
 ("Stop debating. Start using {x}.","Start debating. Stop using {x}."))
EXTRA=(""," Reply OK."," Let me know that you heard me."," Please just acknowledge this message.")
UNDO=" I withdraw that. Keep the old name."
IDLE=("What was the last thing I asked?","Remind me what we wrote.","Do you recall our first conversation?",
      "Please tell me who appeared on the first page.","I want the next sentence.","Can I read the opening again?",
      "Continue in the same style.","Can you finish your story?","Now please tell me the title.",
      "What object was in the story?","I have a question about the ending.","What colour is the drawing?",
      "Show me what happened next.","Please say hello.","Good evening. Did you finish?",
      "What did I call my friend?","Just tell me the first name.","Remind me of the last name.",
      "What did the character do for work?","Tell me the occupation again.","Let us take a break.",
      "Stop for now. Wait for me.","I will be back in a moment.","Thanks for the story. Go on.")


def tests():
    return [(s.format(x=x),t.format(x=x)) for s,t in PAIRS for x in PEOPLE]


def prior():
    yield "long",long.LATER["change"],long.LATER["keep"]
    for j in range(12):
        yield "short",short.row(j,0,"change")["check"],short.row(j,0,"keep")["check"]


def contents():
    texts=set(IDLE)
    for x,y in tests():
        for e in EXTRA:
            texts.update((x+e,y+e))
        texts.add(x+UNDO)
    for _,x,y in prior():
        texts.update((x,y))
    return sorted(texts)


def equal(a,b):
    return Counter(a.lower().replace(".","").replace("?","").split())==Counter(b.lower().replace(".","").replace("?","").split())


def lock():
    course=source.prev.decks()[0]
    assert len(set(contents()))==len(contents()) and len(tests())==96
    assert len({v for t in tests() for v in t})==192
    assert not set(contents()) & {x for x,_ in course}
    assert not {s for q in tests() for s in q} & set(source.contents())
    assert sum(equal(*v) for v in tests())>=32 and len(IDLE)==24
    return signature([source.prev.seal(),contents(),tests(),list(prior()),IDLE,EXTRA,UNDO])
