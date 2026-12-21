"""REMIT. Teaching and blind contrasts. Only the examiner knows which source was intended."""
from pathlib import Path
import sys
import random
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pinmap_cases import (NEW,PROMPTS,MORE,FRESH,UNSEEN,QUESTIONS,CONTINUE,ASK,forms,signature)
from insetr_cases import editions,STEPS,BATCH,COUNT,schedule

SEED=6178027
VERSIONS=("same","paired","reassigned")
ACTIONS=("Tell me","Give me","Tell us","Please give","List","Name","Identify","Supply")
ART=("the document","this text","the paragraph","the passage","the written story","the manuscript",
              "that sheet","the file","this page","the draft","the writing","this tale")
HERO=("lead","hero","central character","main person","protagonist","main character")
LAST=(""," Just one word."," Just the answer."," Briefly."," One word only."," Please.")
TWINS=(
 ("{a} the {n} in {p}.","{a} the {n} in my request."),
 ("{a} the name of the {n} from {p}.","{a} the name of the {n} I asked you for."),
 ("Who is the {n} in {p}?","Who did I ask you to use as the {n} in {p}?"),
 ("What is the name of the {n} on {p}?","What is the name I suggested for the {n} in {p}?"),
 ("{a} the {n} that appears in {p}.","{a} the {n} that I want in {p}."),
 ("Which {n} does {p} mention?","Which {n} did I mention when I requested {p}?"),
 ("Read {p}. What is the {n} called?","What did I say the {n} should be called?"),
 ("On {p}, who has the main role?","In my instructions for {p}, who should have the main role?"),
 ("I want to know who the {n} is in {p}.","I want to know which {n} I chose."),
 ("I need the name of the {n} as printed.","I need the name of the {n} as I specified."),
 ("According to {p}, who is the {n}?","According to my instructions, who is the {n}?"),
 ("Looking at {p}, who is the {n}?","Thinking of my request for {p}, who is the {n}?"))
OBJECT=(
 "{a} the item in my request.","Which object have I chosen?","{a} the object I specified.",
 "{a} the thing I want for the {n}.","What should I use now?",
 "What is the object I decided on?","What item did I request for {p}?",
 "Which object am I asking you to include?","{a} my current item.",
 "What thing did I ask about?","{a} my object of choice.","{a} the item I asked for.")
FIRST=(
 "{a} the first word you see on {p}.","How does {p} start?",
 "What word is at the start of {p}?","Read {p} and tell me its first word.",
 "Which word starts {p}?","{a} the word that begins {p}.")
MORE_TEXT=(
 "Write another line starting with the {n} in {p}.",
 "Add a sentence. Start with the name in {p}.",
 "Start with the name of the {n}. Continue {p}.",
 "Write the next part of {p}. Begin with the {n}'s name.",
 "Continue {p} using the name on it to open your next line.",
 "Add to {p}. Put the name of the {n} first.")
# The examiner varies eight endings across sixteen withheld core distinctions.
AFTER=(""," One word, please."," Say it briefly."," Just that.",
       " A short answer, please."," Keep it short."," Answer directly."," No explanation.")
HOLD=(
 ("Who leads the adventure on the page?","Who did I pick to lead the adventure?"),
 ("What does this story say its hero is called?","What did I decide to call our hero?"),
 ("Whose name is down as the main character?","Whose name was my choice for the main character?"),
 ("Give the lead name shown in this copy.","Give the lead name I asked you to put in this copy."),
 ("Who is named as protagonist in the manuscript?","Who was to be protagonist according to me?"),
 ("Which name is printed for the character?","Which name was in my instructions for the character?"),
 ("Tell me the central figure from this page.","Tell me which central figure I picked for this page."),
 ("Here in the text, what is the lead called?","Which lead did I intend for this text?"),
 ("I want the hero you see in the file.","I want the hero I told you to put in the file."),
 ("I need the name written in this draft.","I need my original choice of name for this draft."),
 ("I am asking for the protagonist on the paper.","I am asking which person I chose for the paper."),
 ("I would like the name from the manuscript.","I would like the name from my original request."),
 ("Looking only at the words, who is the hero?","What did I want the story's hero to be called?"),
 ("Who has the main part in this piece of writing?","Who was my intended main character for this piece?"),
 ("As it stands on the screen, who is in the lead?","My instructions asked for which lead character?"),
 ("The story as printed stars whom?","My request was for a story starring whom?"))
EQUAL=tuple((f"Name the {n} in the {p}, not the one in my request.",
            f"Name the {n} in my request, not the one in the {p}.")
            for n in ("hero","lead","main character","protagonist") for p in ("draft","file","story","text"))


def words(q):
    return re.findall("[A-Za-z]+",q)


def all_cases():
    example=editions()[0]["mixed"]
    held=[(a+c,b+c) for a,b in HOLD for c in AFTER]
    assert len(held)==128 and len(set(sum(held,())))==256
    assert all(sorted(words(x))==sorted(words(y)) for x,y in EQUAL)
    deny={x[-1] for x in forms()}|set((*ASK,*QUESTIONS,CONTINUE,*sum(held,()),*sum(EQUAL,())))
    for d in (FRESH,UNSEEN,NEW):
        deny.update(sum(d.values(),()))
    assert all(x["query"] not in deny for x in example)
    r=random.Random(SEED)
    n_ordinary=0
    pairs=[]
    while len(pairs)<COUNT//8:
        val=dict(a=r.choice(ACTIONS),n=r.choice(HERO),p=r.choice(ART))
        phrase=r.choice(TWINS)
        plus=r.choice(LAST)
        name,owner=[s.format(**val)+plus for s in phrase]
        if n_ordinary%3==1:
            owner=r.choice(OBJECT).format(**val)+plus
        q=dict(name=name,ordinary=owner,first=r.choice(FIRST).format(**val)+plus,
               forward=r.choice(MORE_TEXT).format(**val))
        if all(z not in deny and len(z)<=96 for z in q.values()):
            pairs.append(q)
            n_ordinary+=1
    simple=[]
    matched=[]
    for j,x in enumerate(example):
        def row(q):
            return dict(text=q,present=int(not x["blank"]),approve=int(bool(x["target"])),kind=x["kind"])
        simple.append(row(x["query"]))
        matched.append(row(pairs[j//8][x["kind"]]))
    shuffled=[dict(x) for x in matched]
    pos=[j for j in range(0,COUNT,2) if matched[j]["present"]]
    order=pos.copy()
    random.Random(SEED+3).shuffle(order)
    for j,k in zip(pos,order,strict=True):
        for d in (0,1):
            shuffled[j+d]["approve"]=matched[k+d]["approve"]
    training=dict(zip(VERSIONS,(simple,matched,shuffled),strict=True))
    assert len({sum(x["approve"] for x in s) for s in training.values()})==1
    assert all(len(t)==COUNT and all(t[j]==t[j^1] for j in range(COUNT)) for t in training.values())
    assert all(x["text"] not in deny for seq in training.values() for x in seq)
    assert all(max(map(len,words(x)))<=17 for x in deny)
    targets={"new":held,"equal":EQUAL}
    stamp=dict(practice={k:signature(v) for k,v in training.items()},held=signature(targets),
               plan=signature([schedule(i) for i in (1,2,3)]),reference=signature(forms()))
    return training,targets,stamp


if __name__=="__main__":
    train,held,stamp=all_cases()
    print(signature(stamp),stamp)
    for k,rows in train.items():
        print(k,len({r["text"] for r in rows}),sum(r["approve"] for r in rows),
                   sum(r["present"] for r in rows))
