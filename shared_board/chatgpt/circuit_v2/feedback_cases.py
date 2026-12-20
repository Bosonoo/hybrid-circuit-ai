"""FEEDBACK. Branch after an actual answer and ask again. No answer options."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollcall_cases import KEYS,FRAMES,TRIALS,inputs,QUESTIONS,FILLER,CAP
from satchel_cases import FRAMES as ORIGINAL
from refrain_cases import simple

BRIEF=("neutral","retry","grade","hint","deny")
LONG=("same","detail","teach","maybe","change")
ARMS=BRIEF+LONG+("short",)
CORE=ARMS[:4]
ATTR=dict(name="name",job="job",object="object")
ASKS=dict(name="Tell me their name and nothing else.",job="What is their job? Just the job.",
          object="Which item is it? Just the object.")
LATER=("The sun came out for a little while. It had been a very quiet day so far. "
       "People came and went, and then the street was empty once more. After a while "
       "it began to rain again. That was all I wanted to say for now.")
BASE=("The sun is up.","Can you try again?","That answer was right.",
      "That answer was wrong.","You did not answer.","You stopped too soon.",
      "You added too much.","The word was wrong.","One letter is missing.","You did not stop.")
LEADS=("","Oh, ","One more thing before we go on now. ",
       "Let me come back to this story for just a moment. ",
       "Before we go on, I have one more question about that. ",
       "Before we go on, I have another question for you about the story. ",
       "Now, ","Hi. ","Right. ","I see. ","All right. ","Let us go on. ",
       "Back to the story. ","I have one more question. ","Let me come back to that. ",
       "One other thing before we go. ","Let us stay with the same story. ",
       "I have another question for you about the story. ",
       "Let me come back to this story for a moment. ",
       "I have one more question about the story for you. ",
       "I want to come back to this story for just a moment. ",
       "Before we go on, I have one more question about the story. ")
WIDTH=20


def facts(row):
    decoded=[]
    for template in (FRAMES,ORIGINAL):
        regex=re.escape(template[row["pair"]])
        for k in KEYS:
            regex=regex.replace(re.escape("{"+k+"}"),"(?P<"+k+">[A-Za-z]+)")
        m=re.fullmatch(regex,row["text"])
        if m:
            decoded.append(m.groupdict())
    assert len(decoded)==1,row["pair"]
    return decoded[0]


def accurate(gold,reply):
    return reply["reason"]=="end" and simple(gold)==simple(reply["text"])


def classify(expected,reply):
    answer=simple(reply["text"])
    correct=simple(expected)
    if accurate(expected,reply):
        return 2
    if reply["reason"]!="end":
        return 9
    if not answer:
        return 4
    if reply["reason"]=="end" and correct.startswith(answer):
        return 5
    if (len(answer)>len(correct) and answer.startswith(correct)):
        return 6
    if (len(answer)+1==len(correct)
          and any(answer==correct[:j]+correct[j+1:] for j in range(len(correct)))):
        return 8
    return 7


def body(k,actual,opposite,code,arm):
    if arm=="short":
        return ""
    arm={"same":"neutral","detail":"hint"}.get(arm,arm)
    if arm in BRIEF:
        return BASE[{"neutral":0,"retry":1,"grade":2 if code==2 else 3,
                     "hint":code,"deny":3}[arm]]
    if arm=="maybe":
        return "Imagine "+opposite+". Keep the original "+ATTR[k]+"."
    if arm=="change":
        return "Change the "+ATTR[k]+" to "+opposite+"."
    assert arm=="teach"
    return "The "+ATTR[k]+" is "+actual+"."


def question(k,form):
    return QUESTIONS[KEYS.index(k)][form]


def compose(tokens,phrase,q,arm):
    if arm in BRIEF:
        assert len(tokens(phrase))==5
        return phrase+" "+q
    if not phrase:
        return q
    target=len(tokens(q))+WIDTH
    for starter in LEADS:
        made=starter+phrase+" "+q
        if len(tokens(made))==target:
            return made
    raise ValueError((phrase,q,target))


def messages(tokens,batch,k,form,answers,arm):
    q=question(k,form)
    out=[]
    for j,(row,reply) in enumerate(zip(batch,answers,strict=True)):
        y=row["expected"]
        foil=batch[j^1]["expected"]
        code=classify(y,reply)
        detail=body(k,y,foil,code,arm)
        turn=compose(tokens,detail,q,arm)
        for w in (y,foil,facts(row)[KEYS[(KEYS.index(k)+1)%3]]):
            found=re.search(r"(?<![a-z])"+re.escape(w)+r"(?![a-z])",turn,re.I) is not None
            explicit=(arm=="teach" and w==y) or (arm in ("change","maybe") and w==foil)
            assert found==explicit,(k,form,j,arm,w)
        out.append([1,*tokens(turn),3,2])
    assert len(set(map(len,out)))==1
    return out


def audit(tokens,pool,codec=None):
    from functools import lru_cache
    from book_train import signature
    tokens=lru_cache(maxsize=8192)(tokens)
    bank=[]
    sizes={}
    known=set()
    for deck in ("original","fresh"):
        for k in KEYS:
            rows=inputs(pool,deck,k)
            for j,row in enumerate(rows):
                f=facts(row)
                assert row["expected"]==f[k]
                assert all((v!=facts(rows[j^1])[u])==(u==k) for u,v in f.items())
                known.update(f.values())
            for form in (0,1):
                q=question(k,form)
                assert ASKS[k] not in QUESTIONS[KEYS.index(k)]
                for c in (2,4,5,6,7,8,9):
                    for arm in ARMS:
                        for j,row in enumerate(rows):
                            gold,foil=row["expected"],rows[j^1]["expected"]
                            prompt=body(k,gold,foil,c,arm)
                            msg=compose(tokens,prompt,q,arm)
                            seq=tokens(msg)
                            assert len(seq)==(len(tokens(BASE[0]+" "+q)) if arm in BRIEF else len(tokens(q))+(0 if arm=="short" else WIDTH))
                            for label in (gold,foil):
                                present=bool(re.search(r"(?<![a-z])"+re.escape(label)+r"(?![a-z])",msg,re.I))
                                assert present==((label==gold and arm=="teach")
                                        or (label==foil and arm in ("change","maybe"))),(k,form,j,arm,label)
                            if codec:
                                assert codec.decode([i-8 for i in seq])==msg
                            sizes[len(seq)]=sizes.get(len(seq),0)+1
                            bank.append(seq)
    for s in (LATER,*ASKS.values()):
        assert not set(x.lower() for x in known)&set(re.findall("[a-z]+",s.lower()))
    return dict(width=WIDTH,rows=len(bank),types=len(set(map(tuple,bank))),layout=signature(bank),
        distinct=len(known),later=len(tokens(LATER)),sizes=sorted(sizes.items()))
