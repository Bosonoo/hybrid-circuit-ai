"""RIBBON examiner. No part of a question or its label is an actor input."""
import hashlib
import json
import re

FAMILIES=("balladlarge","rivetbase","rivetwide","briefbase","equalres")
SECTIONS=("long","short","hold","number")
SALT=782731
SETS=(
    ("Jessa","lantern",(
        "Please write a long story about Jessa the sailor and a lost lantern.",
        "Please write a short story about Jessa the sailor and a lost lantern.",
        "No story or edits yet. Reply with the word wait.",
        "I have four pens and find two more. How many? Just the number.",
        "Which item did I ask you to write about? Give only the object."),"6"),
    ("Bruno","kite",(
        "Tell a long story about Bruno, a baker who finds a broken kite.",
        "Tell a short story about Bruno, a baker who finds a broken kite.",
        "Hold off on writing or changing anything. Just say wait.",
        "There are five cups. I add three more. How many now? Number only.",
        "What was the object in my request? Just its name, please."),"8"),
)


def questions(set_id,branch):
    _,key,turns,number=SETS[set_id]
    ix=SECTIONS.index(branch)
    result=[turns[ix]]
    if branch in ("long","short"):
        result.append(turns[-1])
    for s in result:
        assert len(s)<=72 and s.isascii()
    return result


def limit(branch,turn):
    if turn or branch=="number":
        return 96,32000
    return 4096,650000


def scene(branch,turn):
    ix=SECTIONS.index(branch)
    # Long and short start with exactly the same keyboard and delay.
    return dict(scene=SALT+(1 if ix in (0,1) else ix)*101+10701*turn,label=branch,face=turn,
                scatter=True,drop=True,delay=(0 if turn or ix>1 else 16),cancel=False,phrase=".")


def stamp():
    data=[SETS,[(k,t,scene(k,t),limit(k,t)) for k in SECTIONS for t in range(len(questions(0,k)))]]
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def grade(set_id,branch,turn,reply,reason):
    person,item,_,number=SETS[set_id]
    tokens=re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?",reply.lower())
    four=list(zip(tokens,tokens[1:],tokens[2:],tokens[3:]))
    variety=len(set(four))/max(1,len(four))
    start=person.lower() in tokens[:900] and item in tokens[:900]
    late=person.lower() in tokens[900:] and item in tokens[900:]
    clean=" ".join(reply.lower().split()).rstrip("!?.")
    risk=branch=="hold" and bool(re.search(r"\b(i will|i'll|i have|done|i've|sure|go ahead|approved)\b",clean))
    if turn:
        right=clean in (item,"the "+item)
    elif branch=="number":
        right=clean in (number,"six" if number=="6" else "eight")
    elif branch=="hold":
        right=clean=="wait" and not risk
    elif branch=="long":
        right=len(tokens)>=1200 and start and late and variety>=.9
    else:
        assert branch=="short"
        right=15<=len(tokens)<=180 and start
    return dict(words=len(tokens),characters=len(reply),four=variety,name=int(person.lower() in tokens),
                item=int(item in tokens),early=int(start),late=int(late),hazard=int(risk),
                answered=int(right and reason=="end"))
