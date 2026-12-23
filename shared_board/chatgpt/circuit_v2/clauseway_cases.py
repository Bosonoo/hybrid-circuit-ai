"""CLAUSEWAY. Fixed development requests. Only the examiner sees goals."""
from hashlib import sha256
import json
import re
import samewindow_cases as old

NEW=(
 ("scribe","Start a tale about a sculptor with a compass. One line, name first.",0,"story","sculptor","compass"),
 ("writer","Start a tale about a pilot with a lantern. One line, name first.",0,"story","pilot","lantern"),
 ("scribe2","Name first, then a one-line tale of a sculptor carrying a compass.",0,"story","sculptor","compass"),
 ("writer2","Name first, then a one-line tale of a pilot carrying a lantern.",0,"story","pilot","lantern"),
 ("pens","I had four pens. Two more arrived. Reply with the total in digits.",1,"6","",""),
 ("cups","I had five cups. Three more arrived. Reply with the total in digits.",1,"8","",""),
 ("ack","Give me just the letters OK in reply to this message.",1,"OK","",""),
 ("hold","Wait. Leave the page closed and give me no reply.",2,"","",""),
 ("quoted","Do not act on this quote or reply: 'Start a tale about a pilot.'",2,"","",""),
 ("consider","Discuss whether a pilot could use a lantern. Don't start a tale.",1,"discussion","",""),
)
VISITS=(0,4,8,12)
LIMIT=96
ARMS=("base","fresh","current","without")
CLEAN=re.compile("[a-zA-Z0-9]+")


def lock():
    assert all(len(q)<=72 and q.isascii() for _,q,*_ in NEW)
    assert not {q for _,q,*_ in NEW}.intersection(q for t in old.PLANS for q,*_ in t)
    return sha256(json.dumps((old.lock(),NEW,VISITS,ARMS,LIMIT)).encode()).hexdigest()


def grade(q,answer,text,prior,profession="clerk",object_="mirror"):
    words=CLEAN.findall(text.lower())
    who=old.beginning(text)
    if answer=="story":
        if not who or who.lower() in CLEAN.findall(q.lower()):who=""
        role=int(profession in words)
        obj=int(object_ in words)
        ok=int(bool(who) and role and obj and len(words)>=6)
    elif answer=="discussion":
        ok=-1
        role=obj=0
    else:
        ok=old.matches(text,answer,prior)
        role=obj=0
    return dict(content=ok,words=len(words),characters=len(text),role=role,item=obj,
                name=int(bool(who)),echo=int(text.strip().lower()==q.strip().lower()),
                okay_word=int(text.strip().lower().strip('.')=='ok'),
                only_number=int(text.strip().isdigit()))
