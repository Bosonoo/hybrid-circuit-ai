"""CONSULT. Fixed training and held histories, never supplied to an acting reader."""
from random import Random
import re
from lookback_cases import sig,histories,FIELDS,SIZE
from notepad_cases import panel,fresh,MAIN,RECALL

RNG=653917
COUNT=144
METHODS=("delayed","return")
EXERCISES=("normal","weak","erased","shared")
PANELS=("normal","erased","half","interrupt")
LEARN=(
  "What was that {r}? Tell me in chat.",
  "Tell me our {r} now.",
  "Give me the {r} in one word.",
  "Only say the {r} please.",
  "What is our character's {r}?",
  "For story {i}, remind me of the {r}.",
  "In chat, tell me the {r} in story {i}.",
  "Please give me just the {r}.",
  "Remind me what {r} we picked.",
  "What did we choose for the {r}?",
  "Please confirm our {r}.",
  "What {r} do we have?")
TEST=(
  "What is our character's name now? Answer in chat.",
  "What is the name? Please give one word.",
  "Remind me what we chose for the name.",
  "Tell me the name in chat.",
  "Say just the name we picked.",
  "I need the name. One word please.")
BREAK="Another tale has a pilot called {}. Just listen. No reply."


def cases():
    data=histories()
    old=panel("train")
    ix=list(range(MAIN//6))
    r=Random(RNG)
    r.shuffle(ix)
    train=[]
    for j in range(COUNT):
        m=ix[j//6]*6+j%6
        d=old[m].copy()
        # Keep practice accounts in pairs in the same role. The form
        # does not reveal whether the spelling bank will be changed.
        d["ask"]=LEARN[(j//6+3*(j%2)+j//2%3)%len(LEARN)].format(
              r=FIELDS[d["field"]],i=r.randint(1100,3999))
        train.append(d)
    names=[]
    offsets=fresh((MAIN+SIZE*2)*4+SIZE*4)[-SIZE:]
    for j,d in enumerate(data["names"]):
        msg=TEST[(j//2+3*(j%2))%len(TEST)]
        stop=BREAK.format(offsets[j].capitalize())
        names.append(dict(d,query=msg,distraction=stop))
    prior={a for d in train for a in d.values() if isinstance(a,str)}
    assert len(train)==COUNT and len(names)==SIZE
    assert len({r["origin"] for r in train})==COUNT
    assert not set(TEST)&(prior|{d["check"] for d in data["names"]})
    for j,d in enumerate(names):
        assert d["origin"] not in {r["origin"] for r in train}
        assert not set(re.findall("[a-z]+",d["query"].lower()))&set(
                "draft save look check write read file note page open".split())
        assert len(d["distraction"])<=72 and len(d["query"])<=72
    proof=dict(train=sig(train),names=sig(names),earlier=sig(data["familiar"]),
               seed=RNG,study=len(train),unique=len(set(r["ask"] for r in train)))
    return train,names,data["familiar"],proof
