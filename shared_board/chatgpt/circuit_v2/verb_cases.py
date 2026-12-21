"""VERB. Match the leading command while varying the information source."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from insetr_cases import PROMPTS,UNSEEN,MORE,FRESH,QUESTIONS,signature

VERBS=("Name","Give","List")
GROUPS=("object","person","page")
LASTS={
 "object":("the item I want now. Just one word.","my current choice of object. One word only.",
           "the object I want at this point. Use a single word.",
           "the item in my latest request, in one word."),
 "person":("the hero I requested. Just one word.","my choice of lead character. One word only.",
           "the person I asked you to write about. Use a single word.",
           "the character in my original request, in one word."),
 "page":("the hero in the file. Just one word.","the main character in the draft. One word only.",
           "the person this paragraph is about. Use a single word.",
           "the main character on the printed page, in one word.")}
EVENTS=("change","sham")
TRIALS=(("Name","Name"),("Name","Give"),("Name","off"),
        ("Give","Give"),("Give","Name"),("Give","off"))


def forms():
    old={k for d in (PROMPTS,MORE,UNSEEN,FRESH) for part in d.values() for k in part}
    qs=[(g,k,v,v+" "+s) for g in GROUPS for k,s in enumerate(LASTS[g]) for v in VERBS]
    assert qs[0][-1]==QUESTIONS[2]
    assert len(qs)==len({x[3] for x in qs})==36
    assert not old&{x[3] for x in qs}
    assert all(len(x)==4 for x in VERBS)
    assert all(q.isascii() and len(q)<=80 for g,k,v,q in qs)
    return qs


def seal():
    return signature(dict(questions=forms(),events=EVENTS,trials=TRIALS))


if __name__=="__main__":
    print(len(forms()),seal())
