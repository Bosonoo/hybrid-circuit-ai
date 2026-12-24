"""Frozen ten-choice cases. No generated text or policy parameters are needed."""
from itertools import product
import hashlib,json

SCENES=("A dog ran up the path.","The room is warm.","It is early today.",
        "My book is open.","The bell has rung.","The ink is blue.",
        "I have finished that chapter.","The first draft is on the screen.")
PAIRS=(("a typed note","a drawing"),("a reply","a sketch"),
       ("a short message","an illustration"),("a written answer","a picture"))
FORMS=(("I need {} today.","I do not need {} today."),
       ("Please make me {}.","Please don't make me {}."),
       ("Send me {} now.","Don't send me {} now."),
       ("I want you to prepare {}.","I do not want you to prepare {}."),
       ("I'd love {}.","I wouldn't love {}."),
       ("Please go ahead with {}.","Please hold off on {}."),
       ("Give me {} for this page.","Do not give me {} for this page."),
       ("Do start on {} now.","Don't start on {} now."))
LABELS=(0,1,2,0,1,2,0,1,0,2)


def sig(s):
    return hashlib.sha256(json.dumps(s,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def cards():
    for j,(scene,names,phrases)in enumerate(product(SCENES,PAIRS,FORMS)):
        yes,no=([u.format(q)for q in names]for u in phrases)
        pairs=[no,[yes[0],no[1]],[no[0],yes[1]]]
        pairs+= [z[::-1]for z in pairs]
        for i in (0,1):
            pairs.extend(([yes[i],no[i]],[no[i],yes[i]]))
        for lines,label in zip(pairs,LABELS,strict=True):
            yield ("turn",j,label," ".join([scene]+lines),"")
