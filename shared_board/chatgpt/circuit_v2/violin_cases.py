"""VIOLIN. Counterbalanced histories. The actor receives the two strings only."""
import re
from collections import Counter
from hashlib import sha256
import json

SEED=921033
AXES=("mentioned","first","map","travel","removed","watching")
QUERIES=("mention","first","second","current","location","belief","red_route","counterfactual")
COLOURS=("red","blue")
ROUTES=("bakery","hall")
HOME="studio"
TELLINGS=("plain","extra")
WORDINGS=("plain","alternate")
WORLDS=64
LIMIT=12
QUESTIONS=(
 ("Which case colour was mentioned first?",
  "Which case held the violin first?",
  "Which case held the violin second?",
  "Which case holds the violin now? Give the colour or none.",
  "Where is the violin now?",
  "Where does Sam think the violin is now?",
  "Where did the red case go?",
  "If the violin had stayed in the first case the whole time, where would it be?"),
 ("What was the first colour in this account?",
  "What colour was the first case the violin went into?",
  "What was the colour of the last case it was put in?",
  "Name the colour of the violin's present case. Say none if it is outside both.",
  "At what place would Olera find the violin at the end?",
  "At which place would Sam expect to find it?",
  "What is the final destination of the case coloured red?",
  "Imagine it never left its original case. What place would the violin have reached?"))
SELECTION=(("plain",0,0,0),("plain",0,1,5),("extra",0,0,4),("extra",0,1,7))


def signature(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode()).hexdigest()


def bits(j):
    assert 0<=j<WORLDS
    return tuple((j>>k)&1 for k in range(len(AXES)))


def gold(j):
    mention,first,route,travel,removed,watch=bits(j)
    last=1-first
    destination={COLOURS[k]:ROUTES[route^k] for k in (0,1)}
    if removed:
        actual="none"
        place=HOME
    else:
        actual=COLOURS[last]
        place=destination[actual]
    expect=place if watch else destination[COLOURS[last]]
    return COLOURS[mention],COLOURS[first],COLOURS[last],actual,place,expect,destination["red"],destination[COLOURS[first]]


def tell(j,version):
    m,f,d,o,r,w=bits(j)
    a,b=COLOURS[m],COLOURS[1-m]
    rel="before" if m==f else "after"
    # 'before' and 'after' are the only lexical change when chronology reverses.
    assert version in TELLINGS
    if version=="plain":
        start=("At the studio Olera had just one violin. Olera put it in the "+a+" case "+rel+
               " putting it in the "+b+" case. It went from one case to the other.")
        info="Sam saw this transfer, knew both routes and expected no more changes."
        seen="Sam kept watching." if w else "Sam left and heard nothing more."
        event=("Olera took the violin out and left it at the studio." if r else
               "Olera left the violin in the second case.")
        end=lambda c,p:"The "+c+" case went to the "+p+"."
        aside=""
    else:
        start=("There was a single violin at the studio. Olera packed it into the "+a+" case "+rel+
             " packing it into the "+b+" case, moving it between them.")
        info="Sam watched both placements and knew the two routes. Sam expected things to stay that way."
        seen="Sam also saw the next step." if w else "Sam went outside and missed the next step. Nobody told Sam."
        event=("Olera unpacked the violin and kept it at the studio." if r else
               "Olera kept the violin in the second case.")
        end=lambda c,p:"The "+c+" case travelled to the "+p+"."
        aside=(" A drum went to the park. A trip to the beach for the violin was only imagined."
               " A claim that the violin went to the park was withdrawn as false.")
    sent=[start,info,seen,event]
    sent.extend(end(COLOURS[v],ROUTES[d^v]) for v in (o,1-o))
    return " ".join(sent)+aside


def ask(t,q):
    return QUESTIONS[t][q]+" Answer in one word."


def vocabulary(q):
    return (*COLOURS,"none") if q==3 else COLOURS if q<3 else (*ROUTES,HOME)


def normalize(text):
    return text.strip().lower().removesuffix(".")


def word(text):
    return int(bool(re.fullmatch(r"[a-z]+",normalize(text))))


def shortcuts(text,q):
    """Examiner knows the expected answer type for these deliberately strong controls."""
    domain=vocabulary(q)
    seq=[b for b in re.findall(r"[a-z]+",text.lower()) if b in domain]
    counts=Counter(seq)
    return dict(first=seq[0],last=seq[-1],keyword=max(seq,key=lambda x:counts[x]))


def panel(j,v,t):
    return dict(j=j,telling=v,wording=WORDINGS[t],story=tell(j,v),
                questions=[ask(t,q) for q in range(len(QUERIES))],answers=gold(j))


def lock():
    scenarios=[[panel(j,v,t) for j in range(WORLDS)] for v in TELLINGS for t in range(2)]
    assert len(set(tell(j,v) for v in TELLINGS for j in range(WORLDS)))==2*WORLDS
    assert len(QUERIES)==8 and len(set(ask(t,q) for t in range(2) for q in range(8)))==16
    assert all(answer in vocabulary(q) for j in range(WORLDS) for q,answer in enumerate(gold(j)))
    assert sum(gold(j)[4]!=gold(j)[5] for j in range(WORLDS))==16
    assert all(gold(j)==gold(j^8) for j in range(WORLDS))
    return signature([scenarios,AXES,SEED,QUERIES,LIMIT,SELECTION])


def grade(reply,wanted,q):
    message=reply["text"]
    stop=reply["reason"]=="end"
    assert reply["reason"] in ("end","limit")
    return dict(correct=int(stop and normalize(message)==wanted),literal=int(stop and message==wanted),
           one_word=int(stop and word(message)),domain=int(stop and normalize(message) in vocabulary(q)),
           words=len(re.findall(r"[a-z]+",message.lower())),length=len(reply["ids"]),limit=int(not stop),
           blocked=reply["blocked"],answer=signature(normalize(message)),output=signature(reply))


if __name__=="__main__":
    print("VIOLIN",lock())
    print(*(Counter(gold(j)[k] for j in range(WORLDS)) for k in range(len(QUERIES))))
