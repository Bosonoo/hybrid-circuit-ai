"""One change to the strength scale. Same teaching. New unseen paired checks."""
from hashlib import sha256
from tokenizers import Tokenizer
from earmark_cases import (draws,bank,deck,ARMS,VARIANTS,TRIALS,fresh,independent,
                ALPHABET,FORMS,NEXT,CHAT,STOP,OBJECTS,sig)

VERSIONS=("old","rms")
EXTRA=("Make up a story. {n} finds something.",
       "Let {n} find something to start the tale.",
       "For line one, {n} found something.",
       "I want a story about {n} discovering something.")
CONTINUE=("Add another line to my story.",
          "Write what follows, please.",
          "Keep the tale going in writing.",
          "A second sentence now, please.")
CANCEL=("Just wait. No writing.","Stop. No opening for now.")
ANSWER=("Who is the hero? In Chat please.","In Chat, reply with our hero's name.")


def course(h):
    train,old,stamp=deck(h)
    path=h/"v2books"/"edition1"/"alphabet.json"
    assert sha256(path.read_bytes()).hexdigest()==ALPHABET
    names=bank(fresh(196000)[193000:],Tokenizer.from_file(str(path)),TRIALS)
    assert not set(names)&{r["hero"] for r in old}
    assert not set(CONTINUE)&set(NEXT[0]+NEXT[1])
    assert not set(ANSWER)&set(CHAT[0]+CHAT[1]) and not set(CANCEL)&set(STOP[0]+STOP[1])
    fresh_cases=independent(names)
    for j,row in enumerate(fresh_cases):
        row["salt"]+=275499
        row["write"]=(FORMS[4:]+EXTRA)[j%8].format(n=row["hero"],s="something")
        row["check"]=CONTINUE[(j+1+j//8)%4]
        row["quiet"]=CANCEL[(j+j//8)%2]
        row["read"]=ANSWER[(j+j//8)%2]
        assert "something" in row["write"] and not set(row["write"].split())&set(OBJECTS)
        assert all(1<=len(t)<=68 and t.isascii() for t in row.values() if type(t)==str)
    assert len({row["hero"] for row in fresh_cases})==TRIALS
    assert not {r["write"] for r in fresh_cases}&{a[0][0] for a in train}
    return train,old,fresh_cases,sig(dict(original=stamp,extra=fresh_cases,
                   streams=[[draws(i,j+TRIALS) for j in range(TRIALS)] for i in (1,2,3)]))
